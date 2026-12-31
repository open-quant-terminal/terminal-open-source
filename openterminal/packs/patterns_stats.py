"""Chart patterns, known setups, ICT concepts and statistics.

A swing is known n bars after it happened, a signal falls on the close that completes the pattern, and everything learned is learned on earlier bars only.
"""
from __future__ import annotations

import numpy as np
import talib
from numba import njit

from .. import concepts, smc
from ..concepts import _back, _div, _edges, _four, _number, _once, _periods, _side, _spread, _swings
from ..extra import S, after, apart, atr, col, ema, period, roll
from ..smc import ZONE, clock, ny, pivots
from . import Entry
from .averages import _sd

NAN = np.nan
P, B, C, L, A, I = "Price Action", "Bar Structure", "Market Context", "Levels", "Statistic Functions", "ICT and SMC"
SIDE = ("side",)
LIST: list[Entry] = []


def _flat(x):
    return " ".join(x.split())


def put(name, label, group, params, outputs, fn, what, read, formula, words="", stance=None, overlay=False, off=(), bounds=None):
    LIST.append(Entry(name, label, group, params, outputs, overlay, fn, what, read, _flat(formula), words, stance, off, bounds))


def sig(name, label, group, params, fn, what, read, formula, words="", stance=("moment",)):
    put(name, label, group, params, SIDE, fn, what, read, formula + " La sortie side vaut 0 dans tous les autres cas, et une comparaison avec une valeur absente est fausse.",
        words, stance, bounds=(-1, 1))


# Pieces of text shared by several formulas.
T_PIV = """Pivot haut confirmé à la barre i : high[i-n] est égal au maximum de high sur les barres i-2n à i (égalités admises). Pivot bas confirmé à la barre i : low[i-n] est égal au
minimum de low sur les mêmes barres. Rien avant la barre 2n. """
T_ALT = T_PIV + """Suite alternée des pivots : à chaque barre on traite le pivot haut puis le pivot bas. Un pivot de sens contraire au dernier point s'ajoute à la suite. Un pivot de même
sens que le dernier point le remplace s'il est strictement plus extrême (plus haut pour un haut, plus bas pour un bas), sinon il est ignoré. p0 est le dernier point, p1 le précédent, et ainsi de
suite, x0, x1... sont les numéros de barre où ces extrêmes ont eu lieu (i-n au moment de la confirmation). L'état change à chaque ajout ou remplacement. """
T_ONCE = """Un seul signal par état de la suite : après un signal il faut un ajout ou un remplacement pour en avoir un autre. Si l'achat et la vente sont vrais ensemble, l'achat l'emporte. """
T_ATR = """ATR(k) est celui de Wilder : TR = max(high, close précédent) - min(low, close précédent) à partir de la barre 1, première valeur à la barre k = moyenne simple des TR des barres 1 à k,
puis (valeur précédente * (k-1) + TR) / k. """
T_EMA = """EMA(k) a un facteur 2/(k+1) et démarre à la barre k-1 par la moyenne simple des k premières valeurs. """
T_SMA = """SMA(k) est la moyenne simple des k dernières valeurs, barre i comprise, absente avant la barre k-1. Un prix à 1e-9 fois cette moyenne au plus compte
    comme égal à elle. """
T_DAY = """Les jours vont de 00:00 à 24:00 UTC, le jour précédent est le dernier jour présent dans les données avant le jour en cours. Le dimanche soir
    compte avec le lundi quand le marché ferme le week-end. """
T_ADX = """ADX de Wilder sur 14 barres : +DM = hausse du high si elle est strictement positive et strictement supérieure à la baisse du low, sinon 0, -DM l'inverse, TR comme pour l'ATR. Les trois
    sommes
démarrent par l'addition des barres 1 à 13, puis à chaque barre à partir de la barre 14 : somme = somme - somme/14 + valeur du jour. +DI = 100 * somme(+DM)/somme(TR), -DI de même.
DX = 100 * valeur absolue(+DI - -DI) / (+DI + -DI). Le premier ADX, à la barre 27, est la moyenne des DX des barres 14 à 27, puis (précédent * 13 + DX) / 14. """
T_BRK = T_PIV + """Cassure : on garde le dernier pivot haut et le dernier pivot bas confirmés, mis à jour avant le test de la barre. Cassure haussière si close est strictement au-dessus du dernier
pivot haut, qui est alors oublié jusqu'au pivot haut suivant. Sinon, cassure baissière si close est strictement sous le dernier pivot bas, oublié de même. La tendance (0 au départ) prend le sens de
chaque cassure. Une cassure contraire à la tendance en place est un CHoCH, toute autre cassure (la toute première comprise) est un BOS. """
T_ORIGIN = """Bougie d'origine d'une cassure à la barre i de sens s : on part de la barre du pivot cassé. Entre cette barre et la barre i comprises, k est la barre du plus bas low (s haussier)
    ou du plus haut high (s baissier), la plus récente en cas d'égalité. En partant de k et en reculant, on prend la première bougie de sens contraire (close < open strictement pour s haussier,
    close > open pour s baissier), sans dépasser la barre du pivot cassé. S'il n'y en a aucune, la cassure ne laisse pas d'order block. """
T_FVG = """Gap haussier à la barre i : low[i] strictement supérieur à high[i-2], de bord bas high[i-2] et de bord haut low[i]. Gap baissier : high[i] strictement inférieur à low[i-2], de bord bas
    high[i], de bord haut low[i-2]. """
T_HOLD = """Une seule zone est gardée par sens, la plus récente. À chaque barre on supprime d'abord la zone d'achat si close est strictement sous son bord bas et la zone de vente si close est
    strictement
au-dessus de son bord haut, puis on enregistre la zone née à cette barre. Les sorties sont absentes quand il n'y a pas de zone. """
T_RET = """r[i] = ln(close[i] / close[i-1]), absent à la barre 0. """
T_NY = """Les heures sont celles de New York, heure d'été comprise, et c'est l'heure d'ouverture de la barre qui compte. """


# ================================================================ chart patterns

def _new(e):
    return np.r_[False, np.diff(e) > 0]


def _within(r, lo, hi, tol):
    return (r >= lo * (1 - tol)) & (r <= hi * (1 + tol))


def _harmonic(rule):
    def fn(df, n=3, tol=0.1):
        p, _, t, e = _swings(df, n)
        good = _new(e)
        for r, lo, hi in rule(np.abs(p[3] - p[4]), np.abs(p[3] - p[2]), np.abs(p[1] - p[2]), np.abs(p[1] - p[0]), np.abs(p[3] - p[0]), np.abs(p[1] - p[4])):
            good = good & _within(r, lo, hi, tol)
        return _side(good & (t < 0), good & (t > 0))
    return fn


def _xabcd(b, d, cd, c=(0.382, 0.886)):
    return lambda xa, ab, bc, dc, ad, xc: ((_div(ab, xa), *b), (_div(bc, ab), *c), (_div(dc, bc), *cd), (_div(ad, xa), *d))


def three_drives(df, n=3, tol=0.2):
    p, _, t, e = _swings(df, n)
    a, b = np.abs(p[4] - p[3]), np.abs(p[2] - p[1])
    good = _new(e) & _within(_div(a, np.abs(p[4] - p[5])), 0.618, 0.786, tol) & _within(_div(np.abs(p[2] - p[3]), a), 1.272, 1.618, tol)
    good = good & _within(_div(b, np.abs(p[2] - p[3])), 0.618, 0.786, tol) & _within(_div(np.abs(p[0] - p[1]), b), 1.272, 1.618, tol)
    return _side(good & (t < 0), good & (t > 0))


H = {"n": 3, "tol": 0.1}
T_XABCD = T_ALT + """Les points X, A, B, C, D sont p4, p3, p2, p1, p0. Toutes les longueurs sont des valeurs absolues : XA, AB, BC, CD, AD, XC. Le signal ne peut tomber que sur la barre où l'état
    de la suite
change. Un rapport est accepté s'il est entre borne basse * (1 - tol) et borne haute * (1 + tol), bornes comprises. Conditions : """
T_END = """ side = 1 si D est un pivot bas, -1 si D est un pivot haut."""
for _name, _label, _rule, _text, _words in (
    ("GARTLEY", "Gartley Pattern", _xabcd((.618, .618), (.786, .786), (1.13, 1.618)), "AB/XA = 0.618, BC/AB de 0.382 à 0.886, CD/BC de 1.13 à 1.618, AD/XA = 0.786.",
    "gartley, harmonique, harmonic, 222, papillon de gartley"),
    ("BAT", "Bat Pattern", _xabcd((.382, .5), (.886, .886), (1.618, 2.618)), "AB/XA de 0.382 à 0.5, BC/AB de 0.382 à 0.886, CD/BC de 1.618 à 2.618, AD/XA = 0.886.",
    "chauve-souris, harmonique, harmonic bat"),
    ("BUTTERFLY", "Butterfly Pattern", _xabcd((.786, .786), (1.272, 1.618), (1.618, 2.24)), "AB/XA = 0.786, BC/AB de 0.382 à 0.886, CD/BC de 1.618 à 2.24, AD/XA de 1.272 à 1.618.",
    "papillon, harmonique, harmonic butterfly"),
    ("CRAB", "Crab Pattern", _xabcd((.382, .618), (1.618, 1.618), (2.618, 3.618)), "AB/XA de 0.382 à 0.618, BC/AB de 0.382 à 0.886, CD/BC de 2.618 à 3.618, AD/XA = 1.618.",
    "crabe, harmonique, harmonic crab"),
    ("DEEPCRAB", "Deep Crab Pattern", _xabcd((.886, .886), (1.618, 1.618), (2.24, 3.618)), "AB/XA = 0.886, BC/AB de 0.382 à 0.886, CD/BC de 2.24 à 3.618, AD/XA = 1.618.",
    "crabe profond, harmonique, deep crab"),
    ("SHARK", "Shark Pattern", lambda xa, ab, bc, cd, ad, xc: ((_div(bc, ab), 1.13, 1.618), (_div(cd, bc), 1.618, 2.24), (_div(ad, xa), .886, 1.13)),
     "BC/AB de 1.13 à 1.618, CD/BC de 1.618 à 2.24, AD/XA de 0.886 à 1.13. Dans les notations de Carney ces points s'appellent 0, X, A, B, C.", "requin, harmonique, harmonic shark"),
    ("CYPHER", "Cypher Pattern", lambda xa, ab, bc, cd, ad, xc: ((_div(ab, xa), .382, .618), (_div(xc, xa), 1.13, 1.414), (_div(cd, xc), .786, .786)),
     "AB/XA de 0.382 à 0.618, XC/XA de 1.13 à 1.414, CD/XC = 0.786.", "cypher, chiffre, harmonique, harmonic cypher"),
    ("FIVEZERO", "5-0 Pattern", lambda xa, ab, bc, cd, ad, xc: ((_div(ab, xa), 1.13, 1.618), (_div(bc, ab), 1.618, 2.24), (_div(cd, bc), .5, .5)),
     "AB/XA de 1.13 à 1.618, BC/AB de 1.618 à 2.24, CD/BC = 0.5.", "5-0, five zero, cinq zero, harmonique"),
):
    sig(_name, _label, P, H, _harmonic(_rule), f"Repère la figure harmonique {_label.replace(' Pattern', '')} à partir des proportions entre ses quatre jambes.",
        "Un 1 marque la fin d'une figure qui peut faire remonter le prix, un -1 la figure inverse.", T_XABCD + _text + T_END, _words)
sig("THREEDRIVES", "Three Drives Pattern", P, {"n": 3, "tol": 0.2}, three_drives, "Repère trois poussées successives de tailles proportionnées, séparées par deux corrections.",
    "Un 1 marque la troisième poussée vers le bas, souvent la dernière, et un -1 la troisième vers le haut.", T_ALT + """Signal seulement sur la barre où l'état change. Longueurs en valeur
    absolue. Un rapport est
    accepté entre borne basse * (1 - tol) et borne haute * (1 + tol), bornes comprises. Conditions : (p4-p3)/(p4-p5) de 0.618 à 0.786, (p2-p3)/(p4-p3) de 1.272 à 1.618, (p2-p1)/(p2-p3) de 0.618 à
    0.786,
    (p0-p1)/(p2-p1) de 1.272 à 1.618. side = 1 si p0 est un pivot bas, -1 si p0 est un pivot haut.""", "trois poussées, three drives, 3 drives, harmonique")


T_FOUR = """h1 et h0 sont le dernier et l'avant-dernier point haut de la suite, l1 et l0 le dernier et l'avant-dernier point bas. """
T_EDGES = """Pente du haut sh = (h1 - h0) / nombre de barres entre leurs deux extrêmes, pente du bas sl de même avec l1 et l0. Hn est la valeur à la barre i de la droite qui passe par h0 et h1,
    Bn celle de la droite qui passe par l0 et l1. """


def triple(df, n=3, tol=1.0):
    p, _, t, e = _swings(df, n)
    c, u = col(df, "close"), tol * atr(df, 14)
    near = (np.abs(p[0] - p[2]) <= u) & (np.abs(p[2] - p[4]) <= u) & (np.abs(p[0] - p[4]) <= u)
    top, bot = np.maximum(p[1], p[3]), np.minimum(p[1], p[3])
    return _once(near & (t < 0) & (p[5] > top) & (c > top), near & (t > 0) & (p[5] < bot) & (c < bot), e),


sig("TRIPLETOP", "Triple Top and Triple Bottom", P, {"n": 3, "tol": 1.0}, triple, "Repère trois sommets ou trois creux au même niveau, puis la cassure de la ligne de cou.",
    "Un 1 marque la sortie par le haut d'un triple creux, un -1 la sortie par le bas d'un triple sommet.", T_ALT + T_ATR + """p0, p2 et p4 sont proches si leurs trois écarts deux à deux sont au plus
    tol * ATR(14)[i]. side = 1 si p0 est un point bas, les trois sont proches, p5 > max(p1, p3) et close > max(p1, p3). side = -1 si p0 est un point haut, les trois sont proches, p5 < min(p1, p3) et
    close < min(p1, p3). La condition sur p5 dit que la figure retourne bien un mouvement. """ + T_ONCE,
    "triple sommet, triple creux, triple bottom, triple top")


def rounding(df, n=40, fit=0.7):
    c, n = col(df, "close"), max(6, int(n))
    m = len(c)
    up, dn = np.zeros(m, bool), np.zeros(m, bool)
    if m >= n:
        w = np.lib.stride_tricks.sliding_window_view(c, n)
        y = w - w[:, -1:]
        u = np.arange(n) - (n - 1) / 2
        q = u * u - (u * u).mean()
        a1, a2 = y @ u / (u @ u), y @ q / (q @ q)
        total = ((y - y.mean(axis=1)[:, None]) ** 2).sum(axis=1)
        good = (total > 1e-18 * c[n - 1:] ** 2) & (a1 ** 2 * (u @ u) + a2 ** 2 * (q @ q) >= fit * total) & (np.abs(a1) <= np.abs(a2) * n / 3)
        up[n - 1:], dn[n - 1:] = good & (a2 > 0), good & (a2 < 0)
    return _side(up & ~np.r_[False, up[:-1]], dn & ~np.r_[False, dn[:-1]])


sig("ROUNDING", "Rounding Bottom and Rounding Top", P, {"n": 40, "fit": 0.7}, rounding, "Repère un creux ou un sommet arrondi, en forme de soucoupe.",
    "Un 1 signale une soucoupe qui se referme vers le haut, un -1 un dôme qui se referme vers le bas.", """Sur les n dernières clôtures (barre i comprise, n vaut au moins 6), ajuster par moindres
    carrés
    y = a0 + a1*u + a2*u*u avec u = -(n-1)/2, ..., (n-1)/2. R2 = 1 - somme des carrés des résidus / somme des carrés des écarts à la moyenne. Le sommet de la parabole est en u = -a1/(2*a2). La
    forme est
    bonne si R2 >= fit et si la valeur absolue de ce sommet est au plus n/6. side = 1 à la première barre où la forme est bonne avec a2 > 0 (elle ne l'était pas à la barre d'avant), side = -1 de
    même
    avec a2 < 0. Rien si les clôtures sont toutes égales.""", "soucoupe, creux arrondi, sommet arrondi, saucer, rounding bottom, rounding top")


def cup(df, n=5, tol=0.3):
    p, x, t, e = _swings(df, n)
    c, i = col(df, "close"), np.arange(len(df))
    deep, hand = np.abs(p[1] - p[2]), np.abs(p[1] - p[0])
    good = (np.abs(p[3] - p[1]) <= tol * deep) & (hand <= deep / 2) & (i - x[1] <= x[1] - x[3])
    return _once(good & (t < 0) & (c > np.maximum(p[1], p[3])), good & (t > 0) & (c < np.minimum(p[1], p[3])), e),


sig("CUPHANDLE", "Cup and Handle", P, {"n": 5, "tol": 0.3}, cup, "Repère une tasse suivie d'une petite anse, puis la sortie au-dessus du bord.",
    "Un 1 marque la sortie par le haut de la tasse avec anse, un -1 la figure renversée.", T_ALT + """L'anse est p0, le bord droit p1, le fond p2, le bord gauche p3. Profondeur = valeur absolue(p1
    - p2).
    Conditions : valeur absolue(p3 - p1) <= tol * profondeur, valeur absolue(p1 - p0) <= profondeur / 2, et i - x1 <= x1 - x3. side = 1 si de plus p0 est un point bas et close > max(p1, p3). side
    = -1 si
    p0 est un point haut et close < min(p1, p3). """ + T_ONCE, "tasse avec anse, tasse et anse, cup handle, cup & handle")


def pennant(df, n=10, pause=6, mult=2.5):
    h, low, c = col(df, "high", "low", "close")
    n, half = max(1, int(n)), max(2, int(pause) // 2)
    pause = 2 * half
    end = _back(c, pause + 1)
    run, unit = end - _back(c, pause + 1 + n), mult * _back(atr(df, 14), pause + 1)
    top, bot = S(h).rolling(half).max(), S(low).rolling(half).min()
    t2, b2, t1, b1 = _back(top), _back(bot), _back(top, half + 1), _back(bot, half + 1)
    tight = (t2 < t1) & (b2 > b1)
    return _side(tight & (run > unit) & (b1 > end - run / 2) & (c > t2), tight & (run < -unit) & (t1 < end - run / 2) & (c < b2))


sig("PENNANT", "Pennant Breakout", P, {"n": 10, "pause": 6, "mult": 2.5}, pennant, "Repère une forte poussée, une courte pause qui se resserre, puis la sortie dans le même sens.",
    "Un 1 marque la reprise d'une hausse, un -1 la reprise d'une baisse.", T_ATR + """d = max(2, partie entière de pause/2) barres par moitié, soit une pause de 2d barres : i-2d à i-1. Fin de la
    poussée :
    e = i-2d-1. run = close[e] - close[e-n]. t1, b1 : plus haut high et plus bas low de la première moitié (i-2d à i-d-1), t2, b2 : ceux de la seconde (i-d à i-1). Resserrement : t2 < t1 et b2 > b1.
    side = 1 si resserrement, run > mult * ATR(14)[e], b1 > close[e] - run/2 et close[i] > t2. side = -1 si resserrement, run < -mult * ATR(14)[e], t1 < close[e] - run/2 et close[i] < b2.""",
    "fanion, pennant, flamme, drapeau triangulaire")


def rectangle(df, n=3, tol=0.5):
    p, _, t, e = _swings(df, n)
    h1, h0, l1, l0 = _four(p, t)
    c, u = col(df, "close"), tol * atr(df, 14)
    good = (np.abs(h1 - h0) <= u) & (np.abs(l1 - l0) <= u)
    return _once(good & (c > np.maximum(h1, h0)), good & (c < np.minimum(l1, l0)), e),


sig("RECTANGLE", "Rectangle Breakout", P, {"n": 3, "tol": 0.5}, rectangle, "Repère un couloir horizontal fait de deux sommets et de deux creux alignés, puis la sortie.",
    "Un 1 marque la sortie par le haut, un -1 la sortie par le bas.", T_ALT + T_FOUR + T_ATR + """Couloir : valeur absolue(h1 - h0) <= tol * ATR(14)[i] et valeur absolue(l1 - l0) <= tol *
    ATR(14)[i].
    side = 1 si close > max(h1, h0), side = -1 si close < min(l1, l0). """ + T_ONCE, "rectangle, range, couloir horizontal, trading range, congestion")


def _flat_triangle(up):
    def fn(df, n=3, tol=0.5):
        p, x, t, e = _swings(df, n)
        h1, h0, l1, l0 = _four(p, t)
        _, _, top, bot = _edges(p, x, t)
        c, u = col(df, "close"), tol * atr(df, 14)
        good = (np.abs(h1 - h0) <= u) & (l1 - l0 > u) if up else (np.abs(l1 - l0) <= u) & (h0 - h1 > u)
        top, bot = (np.maximum(h1, h0), bot) if up else (top, np.minimum(l1, l0))
        good = good & (top > bot)
        return _once(good & (c > top), good & (c < bot), e),
    return fn


sig("ASCTRIANGLE", "Ascending Triangle Breakout", P, {"n": 3, "tol": 0.5}, _flat_triangle(True), "Repère un plafond horizontal sous lequel les creux montent, puis la sortie.",
    "Un 1 marque la cassure du plafond, un -1 l'échec sous la ligne des creux.", T_ALT + T_FOUR + T_EDGES + T_ATR + """Triangle ascendant : valeur absolue(h1 - h0) <= tol * ATR(14)[i]
    et l1 - l0 > tol * ATR(14)[i].
    Avant la pointe : Bn < max(h1, h0). side = 1 si close > max(h1, h0), side = -1 si close < Bn. """ + T_ONCE, "triangle ascendant, ascending triangle")
sig("DESCTRIANGLE", "Descending Triangle Breakout", P, {"n": 3, "tol": 0.5}, _flat_triangle(False), "Repère un plancher horizontal au-dessus duquel les sommets descendent, puis la sortie.",
    "Un -1 marque la cassure du plancher, un 1 l'échec au-dessus de la ligne des sommets.", T_ALT + T_FOUR + T_EDGES + T_ATR + """Triangle descendant : valeur absolue(l1 - l0) <= tol * ATR(14)[i]
    et h0 - h1 > tol * ATR(14)[i].
    Avant la pointe : Hn > min(l1, l0). side = 1 si close > Hn, side = -1 si close < min(l1, l0). """ + T_ONCE, "triangle descendant, descending triangle")


def channel_break(df, n=3, tol=0.4):
    p, x, t, e = _swings(df, n)
    c, (sh, sl, top, bot) = col(df, "close"), _edges(p, x, t)
    alike = np.abs(sh - sl) <= tol * np.maximum(np.abs(sh), np.abs(sl))
    return _once(alike & (sh < 0) & (sl < 0) & (c > top), alike & (sh > 0) & (sl > 0) & (c < bot), e),


sig("CHANNELBREAK", "Rising and Falling Channel Break", P, {"n": 3, "tol": 0.4}, channel_break, "Repère un canal montant ou descendant aux bords presque parallèles, puis sa cassure à contresens.",
    "Un 1 marque la sortie par le haut d'un canal descendant, un -1 la sortie par le bas d'un canal montant.", T_ALT + T_FOUR + """Pente du haut sh = (h1 - h0) / nombre de barres entre leurs deux
    extrêmes, pente
    du bas sl de même avec l1 et l0. Bords parallèles : valeur absolue(sh - sl) <= tol * max(valeur absolue(sh), valeur absolue(sl)). side = 1 si les bords sont parallèles, sh < 0, sl < 0 et
    close[i] strictement
    au-dessus de la droite du haut prolongée jusqu'à i. side = -1 si les bords sont parallèles, sh > 0, sl > 0 et close[i] strictement sous la droite du bas prolongée jusqu'à i. """ + T_ONCE,
    "canal haussier, canal baissier, rising channel, falling channel, canal parallèle, parallel channel")


def broadening(df, n=3):
    p, x, t, e = _swings(df, n)
    sh, sl, top, bot = _edges(p, x, t)
    c, good = col(df, "close"), (sh > 0) & (sl < 0)
    return _once(good & (c > top), good & (c < bot), e),


sig("BROADENING", "Broadening Formation", P, {"n": 3}, broadening, "Repère un élargissement, avec des sommets de plus en plus hauts et des creux de plus en plus bas, puis la sortie.",
    "Un 1 marque la sortie par le haut, un -1 la sortie par le bas.", T_ALT + T_FOUR + T_EDGES
    + "Élargissement : h1 > h0 et l1 < l0. side = 1 si close > Hn, side = -1 si close < Bn. Un sommet de plus au-dessus du dernier reste dans la figure tant qu'il ne sort pas de la droite. " + T_ONCE,
    "mégaphone, megaphone, élargissement, triangle élargi, broadening top")


@njit(cache=True)
def _island(h, low, n):
    """The signals, and for each one the first bar of the island."""
    m = len(h)
    out, start = np.zeros(m), np.full(m, -1, np.int64)
    for i in range(2, m):
        if h[i] < low[i - 1]:
            floor = np.inf
            for j in range(i - 1, max(0, i - n - 1), -1):
                floor = min(floor, low[j])
                if floor <= h[i]:
                    break
                if floor > h[j - 1]:
                    out[i], start[i] = -1, j
                    break
        elif low[i] > h[i - 1]:
            roof = -np.inf
            for j in range(i - 1, max(0, i - n - 1), -1):
                roof = max(roof, h[j])
                if roof >= low[i]:
                    break
                if roof < low[j - 1]:
                    out[i], start[i] = 1, j
                    break
    return out, start


def island(df, n=10):
    return _island(*col(df, "high", "low"), max(1, int(n)))[:1]


sig("ISLAND", "Island Reversal", P, {"n": 10}, island, "Repère un petit groupe de barres isolé entre deux trous de cotation opposés.",
    "Un -1 marque un îlot au sommet, un 1 un îlot au creux.", """side = -1 à la barre i s'il existe un îlot de k barres (i-k à i-1, k de 1 à n, i-k >= 1) dont le plus bas low est strictement
    supérieur à high[i]
    et strictement supérieur à high[i-k-1]. side = 1 si le plus haut high de l'îlot est strictement inférieur à low[i] et strictement inférieur à low[i-k-1].""",
    "îlot de retournement, ilot, island top, island bottom")


@njit(cache=True)
def _vee(h, low, c, a, n, mult):
    m = len(c)
    out, used_l, used_h = np.zeros(m), -1, -1
    for i in range(1, m):
        if np.isnan(a[i]):
            continue
        k = q = i - 1
        for j in range(i - 1, max(0, i - n) - 1, -1):
            if low[j] < low[k]:
                k = j
            if h[j] > h[q]:
                q = j
        for s in (1, -1):
            e = k if s > 0 else q
            far, tip = 0.0, True
            for j in range(max(0, e - n), e):
                if s > 0:
                    far = max(far, h[j] - low[e])
                    tip = tip and low[j] >= low[e]
                else:
                    far = max(far, h[e] - low[j])
                    tip = tip and h[j] <= h[e]
            back = c[i] - low[e] if s > 0 else h[e] - c[i]
            if tip and far > 0 and far >= mult * a[i] and back >= 0.618 * far and e != (used_l if s > 0 else used_h) and out[i] == 0:
                out[i] = s
                if s > 0:
                    used_l = e
                else:
                    used_h = e
    return out


def vee(df, n=10, mult=4.0):
    return _vee(*col(df, "high", "low", "close"), atr(df, 14), max(1, int(n)), float(mult)),


sig("VREVERSAL", "V Reversal", P, {"n": 10, "mult": 4.0}, vee, "Repère une chute violente reprise presque aussitôt, ou l'inverse.",
    "Un 1 marque un creux en V dont plus de 60% de la chute est repris, un -1 un sommet en V renversé.", T_ATR + """Creux : e est la barre du plus bas low parmi i-n à i-1 (au plus tôt la barre 0),
    la plus récente
    en cas d'égalité. Aucun low des barres e-n à e-1 n'est strictement inférieur à low[e]. Chute = plus haut high des barres e-n à e-1 (au plus tôt la barre 0) moins low[e], strictement positive
    et au moins
    mult * ATR(14)[i]. side = 1 si close[i] - low[e] >= 0.618 * chute. Un creux e ne donne qu'un signal de suite (le dernier creux utilisé est retenu). side = -1 pour la règle miroir sur le plus
    haut high, testée
    seulement si side n'est pas déjà 1 à cette barre.""", "creux en V, sommet en V, v bottom, v top, spike reversal")


def _one_two_three(df, n):
    p, _, t, e = _swings(df, n)
    c = col(df, "close")
    return p, _once((t < 0) & (p[2] < p[4]) & (p[1] < p[3]) & (p[0] > p[2]) & (c > p[1]), (t > 0) & (p[2] > p[4]) & (p[1] > p[3]) & (p[0] < p[2]) & (c < p[1]), e)


def reversal_123(df, n=3):
    return _one_two_three(df, n)[1],


T_123 = """Achat 1-2-3 : p0 (point 3) est un point bas, p2 (point 1) < p4, p1 (point 2) < p3, p0 > p2 et close > p1. Vente : p0 est un point haut, p2 > p4, p1 > p3, p0 < p2 et close < p1.
    """ + T_ONCE
sig("REVERSAL123", "1-2-3 Reversal", P, {"n": 3}, reversal_123, "Repère le retournement en trois points, un extrême, un rebond, puis un second essai qui échoue.",
    "Un 1 marque la cassure du point 2 après une baisse, un -1 après une hausse.", T_ALT + T_123 + "side = 1 pour l'achat, -1 pour la vente.", "1-2-3, 123, retournement 1 2 3, one two three")


@njit(cache=True)
def _hook(c, sig, stop, top, bot, n):
    """The signals, and for each one the bar of its 1-2-3 and the bar of the hook."""
    m = len(c)
    out, first, hook, at = np.zeros(m), np.full(m, -1, np.int64), np.full(m, -1, np.int64), -1
    s, born, line, level = 0.0, 0, np.nan, np.nan
    for i in range(m):
        if s != 0:
            x = top[i] if s > 0 else bot[i]
            if s * (c[i] - line) < 0:
                s = 0.0
            elif s * (c[i] - level) > 0:
                out[i], first[i], hook[i], s = s, born, at, 0.0
            elif np.isnan(level) and not np.isnan(x) and i - n >= born:
                level, at = x, i - n
        if sig[i] != 0:
            s, born, line, level = sig[i], i, stop[i], np.nan
    return out, first, hook


def ross(df, n=3):
    p, s = _one_two_three(df, n)
    return _hook(col(df, "close"), s, p[0], *pivots(df, n), max(1, int(n)))[:1]


sig("ROSSHOOK", "Ross Hook", P, {"n": 3}, ross, "Repère le premier arrêt du prix après un 1-2-3, puis la reprise au-delà de cet arrêt.",
    "Un 1 marque la reprise de la hausse au-dessus du crochet, un -1 la reprise de la baisse.", T_ALT + T_123 + """Après un 1-2-3 de sens s à la barre b, on retient le stop = p0 à cette barre. Le
    crochet est
    le premier pivot haut (s haussier) ou bas (s baissier) dont l'extrême a eu lieu à la barre b ou après, pris dès sa confirmation. À chaque barre après b, dans cet ordre : si close est
    strictement au-delà du stop
    à contresens, on abandonne. Sinon, si le crochet est connu depuis une barre précédente et que close le dépasse strictement dans le sens s, side = s et on repart à zéro. Un nouveau 1-2-3 remplace
    toujours le précédent, en fin de barre.""", "crochet de ross, ross hook, joe ross")


def wolfe(df, n=3):
    p, x, t, e = _swings(df, n)
    line = p[4] + _div((p[2] - p[4]) * (x[0] - x[4]), x[2] - x[4])
    return _side(_new(e) & (t < 0) & (p[2] < p[4]) & (p[1] > p[4]) & (p[1] < p[3]) & (p[0] < line), _new(e) & (t > 0) & (p[2] > p[4]) & (p[1] < p[4]) & (p[1] > p[3]) & (p[0] > line))


sig("WOLFE", "Wolfe Wave", P, {"n": 3}, wolfe, "Repère la vague de Wolfe, cinq points dont le dernier déborde la ligne tracée par le premier et le troisième.",
    "Un 1 marque la fin d'une vague baissière avec retour probable vers le haut, un -1 l'inverse.", T_ALT + """Points 1 à 5 = p4, p3, p2, p1, p0. Le signal tombe seulement sur la barre où l'état
    change. Ligne 1-3 en x0 :
    p4 + (p2 - p4) * (x0 - x4) / (x2 - x4). side = 1 si p0 est un point bas, p2 < p4, p4 < p1 < p3 et p0 < ligne. side = -1 si p0 est un point haut, p2 > p4, p3 < p1 < p4 et p0 > ligne.""",
    "vague de wolfe, wolfe wave, wolfe waves")


def dead_cat(df, n=3, mult=4.0):
    p, _, t, e = _swings(df, n)
    c, leg = col(df, "close"), np.abs(p[2] - p[1])
    r = _div(np.abs(p[0] - p[1]), leg)
    good = (leg >= mult * atr(df, 14)) & (r >= 0.2) & (r <= 0.5)
    return _once(good & (t < 0) & (c > p[1]), good & (t > 0) & (c < p[1]), e),


sig("DEADCAT", "Dead Cat Bounce", P, {"n": 3, "mult": 4.0}, dead_cat, "Repère un petit rebond après une forte chute, puis la rechute sous le creux.",
    "Un -1 marque la rechute après le rebond, un 1 la même figure à l'envers.", T_ALT + T_ATR + """Jambe = valeur absolue(p2 - p1), rebond = valeur absolue(p0 - p1) / jambe. Conditions : jambe >=
    mult * ATR(14)[i]
    et rebond entre 0.2 et 0.5, bornes comprises. side = -1 si p0 est un point haut et close < p1. side = 1 si p0 est un point bas et close > p1. """ + T_ONCE, "rebond du chat mort, dead cat, dcb")


def measured(df, n=5):
    p, _, t, _ = _swings(df, n)
    return p[0] + p[1] - p[2], np.where(np.isnan(p[2]), 0.0, -t)


put("MEASUREDMOVE", "Measured Move Target", P, {"n": 5}, ("target", "side"), measured, "Donne l'objectif obtenu en reportant la dernière poussée à partir du dernier point tournant.",
    "La ligne est un objectif possible et le sens indique si cette poussée va vers le haut ou vers le bas.", T_ALT + """target = p0 + (p1 - p2), absent tant qu'il n'y a pas trois points. side = 1
    si p0 est un point bas,
    -1 si p0 est un point haut, 0 tant qu'il n'y a pas trois points.""", "mouvement mesuré, objectif, projection, measured move, swing projection", ("signed", 1), True, ("side",))


def base_break(df, n=20, mult=4.0):
    h, low, c = col(df, "high", "low", "close")
    n = max(2, int(n))
    top, bot = _back(S(h).rolling(n).max()), _back(S(low).rolling(n).min())
    calm = top - bot <= mult * _back(atr(df, 14))
    return _side(calm & (c > top), calm & (c < bot))


sig("BASEBREAK", "Base Breakout", P, {"n": 20, "mult": 4.0}, base_break, "Repère une longue pause étroite, puis la clôture qui en sort.",
    "Un 1 marque la sortie de la base par le haut, un -1 par le bas.", T_ATR + """top et bot sont le plus haut high et le plus bas low des n barres i-n à i-1. Base étroite : top - bot <= mult *
    ATR(14)[i-1].
    side = 1 si la base est étroite et close[i] > top, side = -1 si elle est étroite et close[i] < bot.""", "sortie de base, flat base, base plate, consolidation, range breakout")


def vcp(df, n=3, shrink=0.8, trend=50):
    p, _, t, e = _swings(df, n)
    c = col(df, "close")
    d2, d1, d0 = (_div(p[k] - p[k - 1], p[k]) for k in (5, 3, 1))
    up = (t < 0) & (d0 > 0) & (d1 <= shrink * d2) & (d0 <= shrink * d1) & (c > p[1]) & (apart(c, roll(c, max(2, int(trend)))) > 0)
    return _once(up, np.zeros(len(c), bool), e),


sig("VCP", "Volatility Contraction Pattern", P, {"n": 3, "shrink": 0.8, "trend": 50}, vcp, "Repère trois replis de plus en plus petits dans une hausse, puis la sortie par le haut.",
    "Un 1 marque la sortie après le resserrement, et la figure n'existe que dans le sens de l'achat.", T_ALT + T_SMA + """Profondeurs des trois derniers replis : d2 = (p5 - p4)/p5, d1 = (p3 -
    p2)/p3,
    d0 = (p1 - p0)/p1. side = 1 si p0 est un point bas, d0 > 0, d1 <= shrink * d2, d0 <= shrink * d1, close > p1 et close > SMA(trend) des clôtures. """ + T_ONCE
    + "Version simplifiée de la figure de Mark Minervini, sans la condition de volume.", "vcp, minervini, contraction de volatilité, volatility contraction")


def quasimodo(df, n=3):
    p, _, t, e = _swings(df, n)
    h, low, c = col(df, "high", "low", "close")
    return _once((t > 0) & (p[1] < p[3]) & (p[0] > p[2]) & (low <= p[3]) & (c > p[1]), (t < 0) & (p[1] > p[3]) & (p[0] < p[2]) & (h >= p[3]) & (c < p[1]), e),


sig("QUASIMODO", "Quasimodo Pattern", P, {"n": 3}, quasimodo, "Repère un nouvel extrême aussitôt suivi d'une cassure inverse, puis le retour sur l'épaule gauche.",
    "Un 1 marque le retour sur l'épaule gauche après un retournement à la hausse, un -1 l'inverse.", T_ALT + """side = 1 si p0 est un point haut, p1 < p3, p0 > p2, low[i] <= p3 et close[i] > p1.
    side = -1 si p0 est un point bas, p1 > p3, p0 < p2, high[i] >= p3 et close[i] < p1. """ + T_ONCE, "quasimodo, qm, qml, over and under, épaule gauche")


def three_push(df, n=3):
    p, _, t, e = _swings(df, n)
    c, a, b = col(df, "close"), t * (p[0] - p[2]), t * (p[2] - p[4])
    good = (a > 0) & (b > 0) & (a < b)
    return _once(good & (t < 0) & (c > p[1]), good & (t > 0) & (c < p[1]), e),


sig("THREEPUSH", "Three Push Exhaustion", P, {"n": 3}, three_push, "Repère trois poussées dans le même sens, la dernière plus faible que la précédente, puis le retournement.",
    "Un -1 marque la fin de trois poussées à la hausse, un 1 la fin de trois poussées à la baisse.", T_ALT + """side = -1 si p0 est un point haut, p0 > p2 > p4, p0 - p2 < p2 - p4 et close < p1.
    side = 1 si p0 est un point bas, p0 < p2 < p4, p2 - p0 < p4 - p2 et close > p1. """ + T_ONCE, "trois poussées, three pushes, 3 push, three push wedge, essoufflement")


def two_legs(df, n=3):
    p, _, t, e = _swings(df, n)
    c = col(df, "close")
    up = (t < 0) & (p[0] < p[2]) & (p[1] < p[3]) & (p[0] > p[4]) & (c > p[1])
    return _once(up, (t > 0) & (p[0] > p[2]) & (p[1] > p[3]) & (p[0] < p[4]) & (c < p[1]), e),


sig("TWOLEGS", "Two-Legged Pullback", P, {"n": 3}, two_legs, "Repère un repli en deux jambes qui garde le dernier creux important, puis la reprise.",
    "Un 1 marque la reprise de la hausse après un repli en deux temps, un -1 la reprise de la baisse.", T_ALT + """side = 1 si p0 est un point bas, p0 < p2, p1 < p3, p0 > p4 et close > p1.
    side = -1 si p0 est un point haut, p0 > p2, p1 > p3, p0 < p4 et close < p1. """ + T_ONCE, "repli en deux jambes, abc, correction abc, two legged pullback, complex pullback")


# ================================================================ candles and bars

def outside_break(df):
    h, low, c = col(df, "high", "low", "close")
    a, b = _back(h), _back(low)
    return _side((h > a) & (low < b) & (c > a), (h > a) & (low < b) & (c < b))


sig("OUTSIDEBREAK", "Outside Bar Close", P, {}, outside_break, "Repère une barre qui dépasse la précédente des deux côtés et clôture en dehors d'elle.",
    "Un 1 quand la clôture est au-dessus de la barre précédente, un -1 quand elle est dessous.", """Barre extérieure : high[i] > high[i-1] et low[i] < low[i-1]. side = 1 si elle l'est et close[i]
    > high[i-1],
    side = -1 si elle l'est et close[i] < low[i-1].""", "barre extérieure, outside bar, outside reversal, avalement de barre")


def engulf_trend(df, trend=50):
    o, c = col(df, "open", "close")
    o1, c1, m = _back(o), _back(c), ema(c, trend)
    return _side((c1 < o1) & (c > o) & (o <= c1) & (c > o1) & (c > m), (c1 > o1) & (c < o) & (o >= c1) & (c < o1) & (c < m))


sig("ENGULFTREND", "Engulfing with the Trend", P, {"trend": 50}, engulf_trend, "Repère un avalement de bougie qui va dans le sens de la moyenne mobile.",
    "Un 1 marque un avalement haussier au-dessus de la moyenne, un -1 un avalement baissier dessous.", T_EMA + """side = 1 si close[i-1] < open[i-1], close > open, open <= close[i-1], close >
    open[i-1] et
    close > EMA(trend) des clôtures. side = -1 si close[i-1] > open[i-1], close < open, open >= close[i-1], close < open[i-1] et close < EMA(trend). trend vaut au moins 2.""",
    "avalement, englobante, engulfing trend, avalement dans la tendance")


@njit(cache=True)
def _mother(h, low):
    m = len(h)
    a, b, k = np.empty(m), np.empty(m), np.zeros(m)
    for i in range(m):
        if i and h[i] <= a[i - 1] and low[i] >= b[i - 1]:
            a[i], b[i], k[i] = a[i - 1], b[i - 1], k[i - 1] + 1
        else:
            a[i], b[i] = h[i], low[i]
    return a, b, k


T_MOTHER = """La barre mère est la barre 0 au départ. À chaque barre, si high[i] <= high de la mère et low[i] >= low de la mère, la barre est contenue et la mère ne change pas. Sinon la barre i
    devient la
nouvelle barre mère. """
put("INSIDECOUNT", "Bars inside the Mother Bar", B, {}, ("count",), lambda df: (_mother(*col(df, "high", "low"))[2],), "Compte les barres de suite contenues dans la dernière grande barre.",
    "Plus le compte monte, plus le marché se comprime avant de choisir un sens.", T_MOTHER + "count est le nombre de barres contenues depuis la barre mère, 0 sur la barre mère elle-même.",
    "inside bar, barres intérieures, compression, série d'inside bars, inside bar count", None, bounds=(0, None))
put("MOTHERBAR", "Mother Bar Range", L, {}, ("high", "low"), lambda df: _mother(*col(df, "high", "low"))[:2], "Trace le haut et le bas de la barre mère, celle qui contient les barres suivantes.",
    "Une clôture au-dessus du haut ou sous le bas marque la sortie de la compression.", T_MOTHER + "high et low sont le high et le low de la barre mère en vigueur après la barre i.",
    "barre mère, mother bar, mother candle, bougie mère", ("breakout", 0, 1), True)


def double_inside(df):
    h, low, c = col(df, "high", "low", "close")
    a, b = np.array([_back(h, k) for k in (1, 2, 3)]), np.array([_back(low, k) for k in (1, 2, 3)])
    good = (a[0] < a[1]) & (a[1] < a[2]) & (b[0] > b[1]) & (b[1] > b[2])
    return _side(good & (c > a[1]), good & (c < b[1]))


sig("DOUBLEINSIDE", "Double Inside Bar Breakout", P, {}, double_inside, "Repère deux barres intérieures de suite, puis la clôture qui en sort.",
    "Un 1 marque la sortie par le haut, un -1 la sortie par le bas.", """Deux barres intérieures : high[i-1] < high[i-2] < high[i-3] et low[i-1] > low[i-2] > low[i-3]. side = 1 si close[i] >
    high[i-2],
    side = -1 si close[i] < low[i-2].""", "ii, iii, double inside bar, deux inside bars, barres intérieures")


def _body_usual(o, c, n, lag):
    return _back(S(np.abs(c - o)).rolling(max(2, int(n))).mean(), lag)


def railway(df, n=20, mult=1.2):
    o, c = col(df, "open", "close")
    b, usual = c - o, _body_usual(o, c, n, 2)
    b1 = _back(b)
    good = (np.minimum(np.abs(b), np.abs(b1)) > mult * usual) & (np.minimum(np.abs(b), np.abs(b1)) >= 0.75 * np.maximum(np.abs(b), np.abs(b1)))
    return _side(good & (b > 0) & (b1 < 0), good & (b < 0) & (b1 > 0))


sig("RAILWAY", "Railway Tracks", P, {"n": 20, "mult": 1.2}, railway, "Repère deux grandes bougies voisines de même taille et de sens opposés, comme des rails.",
    "Un 1 quand la seconde bougie est haussière, un -1 quand elle est baissière.", """Corps b[i] = close[i] - open[i]. Taille habituelle = moyenne des valeurs absolues des corps des n barres i-n-1
    à i-2.
    Soit petit et grand le plus petit et le plus grand des deux corps b[i] et b[i-1] en valeur absolue. Conditions : petit > mult * taille habituelle et petit >= 0.75 * grand. side = 1 si b[i] > 0
    et b[i-1] < 0,
    side = -1 si b[i] < 0 et b[i-1] > 0.""", "rails de chemin de fer, railroad tracks, railway tracks, rails")


def exhaustion(df, n=20, mult=1.6):
    h, low, c = col(df, "high", "low", "close")
    n = max(2, int(n))
    size, place = h - low, _div(c - low, h - low)
    big = size > mult * _back(S(size).rolling(n).mean())
    return _side(big & (low < _back(S(low).rolling(n).min())) & (place >= 0.5), big & (h > _back(S(h).rolling(n).max())) & (place <= 0.5))


sig("EXHAUSTBAR", "Exhaustion Bar", P, {"n": 20, "mult": 1.6}, exhaustion, "Repère une barre énorme qui fait un nouvel extrême puis rend au moins la moitié du chemin.",
    "Un 1 marque un épuisement de la baisse, un -1 un épuisement de la hausse.", """Taille = high - low. Grande barre : taille[i] > mult * moyenne des tailles des n barres i-n à i-1.
    side = 1 si grande barre, low[i] < plus bas low des barres i-n à i-1 et (close - low)/(high - low) >= 0.5. side = -1 si grande barre, high[i] > plus haut high des barres i-n à i-1
    et (close - low)/(high - low) <= 0.5.""", "barre d'épuisement, exhaustion bar, climax bar, capitulation")


# Prices are not whole numbers for a computer: 101.3 - 101.0 and 100.8 - 100.5 differ in their last digit. Under this, two sizes or two shares are equal.
TINY = 1e-9


def _after_narrow(df, n, need_inside):
    h, low, c = col(df, "high", "low", "close")
    r = S(h - low)
    tight = r <= r.rolling(max(2, int(n))).min() + TINY * np.abs(c)
    if need_inside:
        tight = tight & (S(h) < S(h).shift()) & (S(low) > S(low).shift())
    tight = np.r_[False, tight.to_numpy()[:-1]]
    return _side(tight & (c > _back(h)), tight & (c < _back(low)))


sig("NRBREAK", "Narrow Range Breakout (NR4, NR7)", P, {"n": 7}, lambda df, n=7: _after_narrow(df, n, False), "Repère la plus petite barre des n dernières, puis la clôture qui en sort.",
    "Un 1 marque la sortie par le haut de la petite barre, un -1 la sortie par le bas.", """Taille = high - low. La barre i-1 est étroite si sa taille est inférieure ou égale à la plus petite
    taille des n barres i-n à i-1
    (n au moins 2, égalités admises). side = 1 si elle est étroite et close[i] > high[i-1], side = -1 si elle est étroite et close[i] < low[i-1].""",
    "nr7, nr4, narrow range, cassure nr7, crabel, barre étroite")
sig("IDNR4", "Inside Day NR4 Breakout", P, {"n": 4}, lambda df, n=4: _after_narrow(df, n, True), "Repère une barre à la fois intérieure "
    "et la plus petite des n dernières, puis la clôture qui en sort.",
    "Un 1 marque la sortie par le haut, un -1 la sortie par le bas.", """Taille = high - low. La barre i-1 convient si sa taille est inférieure ou égale à la plus petite taille des n barres i-n à
    i-1 (n au moins 2) et si
    high[i-1] < high[i-2] et low[i-1] > low[i-2]. side = 1 si elle convient et close[i] > high[i-1], side = -1 si elle convient et close[i] < low[i-1].""",
    "id/nr4, idnr4, inside day nr4, crabel, raschke, volatilité historique")


def wide_follow(df, n=20, mult=1.5):
    h, low, c = col(df, "high", "low", "close")
    d = _back(smc._displaced(df, max(2, int(n)), mult))
    return _side((d > 0) & (c > _back(h)), (d < 0) & (c < _back(low)))


sig("WIDEFOLLOW", "Wide Bar Follow-Through", P, {"n": 20, "mult": 1.5}, wide_follow, "Repère une grande bougie confirmée par la suivante, qui clôture encore plus loin.",
    "Un 1 marque une poussée haussière confirmée, un -1 une poussée baissière confirmée.", """Corps = valeur absolue(close - open). La barre i-1 est grande si son corps est strictement supérieur à
    mult * moyenne des corps des n
    barres i-1-n à i-2 et au moins égal à 0.6 * (high[i-1] - low[i-1]). side = 1 si elle est grande, close[i-1] > open[i-1] et close[i] > high[i-1]. side = -1 si elle est grande, close[i-1] <
    open[i-1]
    et close[i] < low[i-1].""", "bougie de poussée, wide range bar, follow through, elephant bar, momentum bar, ignition")


def gap_go(df):
    o, h, low, c = col(df, "open", "high", "low", "close")
    return _side((o > _back(h)) & (c > o), (o < _back(low)) & (c < o))


sig("GAPGO", "Gap and Go", P, {}, gap_go, "Repère une ouverture au-delà de toute la barre précédente qui continue dans le même sens.",
    "Un 1 marque un trou à la hausse confirmé par la clôture, un -1 un trou à la baisse confirmé.", """side = 1 si open[i] > high[i-1] et close[i] > open[i]. side = -1 si open[i] < low[i-1] et
    close[i] < open[i].
    Sur un marché coté sans interruption, il n'y a presque jamais de trou et la sortie reste à 0.""", "gap and go, gap & go, gap haussier, trou de cotation, gap up")


def _day_parts(df):
    """Rank of the day of each bar, and the open, high, low, close of the day before."""
    b, k = _periods(period(df, "day"), df)
    return b, k


def gap_fill(df):
    b, k = _day_parts(df)
    g = df.groupby(k)
    first, last = _spread(b["open"], k), _spread(b["close"].shift(), k)
    size = first - last
    size = np.where(np.abs(size) > 1e-9 * np.abs(last), size, NAN)
    seen = np.where(size > 0, first - g["low"].cummin().to_numpy("float64"), g["high"].cummax().to_numpy("float64") - first)
    return np.clip(100 * seen / np.abs(size), 0, 100),


put("GAPFILL", "Share of the Day Gap Filled %", C, {}, ("filled",), gap_fill, "Mesure la part du trou d'ouverture du jour déjà comblée par le prix.",
    "À 100 le prix est revenu à la clôture de la veille, à 0 le trou est intact.", T_DAY + """O = open de la première barre du jour, K = close de la dernière barre du jour précédent, gap = O - K.
    Si gap > 0 :
    filled = 100 * (O - plus bas low du jour jusqu'à la barre i) / gap. Si gap < 0 : filled = 100 * (plus haut high du jour jusqu'à i - O) / (-gap). Résultat borné entre 0 et 100. Absent si la
    valeur absolue du gap est
    au plus 1e-9 * K ou s'il n'y a pas de jour précédent.""", "comblement de gap, gap fill, gap comblé, fermeture du gap", None, bounds=(0, 100))


def _first(cond, key):
    """True on the first bar of each period where the condition holds."""
    x = S(np.asarray(cond, "int64")).groupby(np.asarray(key)).cumsum().to_numpy()
    return np.asarray(cond, bool) & (x == 1)


def oops(df):
    b, k = _day_parts(df)
    c, first = col(df, "close"), _spread(b["open"], k)
    h, low = _spread(b["high"].shift(), k), _spread(b["low"].shift(), k)
    return _side(_first((first < low) & (c > low), k), _first((first > h) & (c < h), k))


sig("OOPS", "Opening Gap Reversal (Oops)", P, {}, oops, "Repère une ouverture au-delà de l'extrême de la veille, aussitôt reprise par le marché.",
    "Un 1 marque la reprise du plus bas de la veille, un -1 la perte de son plus haut.", T_DAY + """O = open de la première barre du jour, H et B = plus haut et plus bas du jour précédent. side =
    1 à la première barre
    du jour où O < B et close > B. side = -1 à la première barre du jour où O > H et close < H. Version de Larry Williams, signal donné à la clôture de la barre.""",
    "oops, larry williams, gap reversal, retournement de gap, gap down reversal, gap baissier repris")


def doji_trend(df, n=5, mult=1.5):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n = max(1, int(n))
    doji = (np.abs(c - o) <= 0.1 * (h - low)) & (h > low)
    doji = np.r_[False, doji[:-1]]
    run, unit = _back(c, 2) - _back(c, 2 + n), mult * _back(atr(df, 14))
    return _side(doji & (run < -unit) & (c > _back(h)), doji & (run > unit) & (c < _back(low)))


sig("DOJITREND", "Doji after a Trend", P, {"n": 5, "mult": 1.5}, doji_trend, "Repère un doji après une poussée, confirmé par une clôture en sens inverse.",
    "Un 1 marque la fin possible d'une baisse, un -1 la fin possible d'une hausse.", T_ATR + """Doji à la barre i-1 : valeur absolue(close - open) <= 0.1 * (high - low) et high > low.
    Poussée = close[i-2] - close[i-2-n]. side = 1 si doji, poussée < -mult * ATR(14)[i-1] et close[i] > high[i-1]. side = -1 si doji, poussée > mult * ATR(14)[i-1] et close[i] < low[i-1].""",
    "doji, doji de retournement, indécision, doji reversal")


def marubozu(df, n=20, mult=1.5):
    o, h, low, c, v = col(df, "open", "high", "low", "close", "volume")
    good = (np.abs(c - o) >= 0.9 * (h - low)) & (v > mult * _back(S(v).rolling(max(2, int(n))).mean()))
    return _side(good & (c > o), good & (c < o))


sig("MARUBOZUVOL", "Marubozu with Volume", P, {"n": 20, "mult": 1.5}, marubozu, "Repère une bougie presque sans mèche accompagnée d'un volume supérieur à l'habitude.",
    "Un 1 marque une bougie pleine haussière, un -1 une bougie pleine baissière.", """side = signe de (close - open) si valeur absolue(close - open) >= 0.9 * (high - low) et volume[i] strictement
    supérieur à
    mult * moyenne des volumes des n barres i-n à i-1.""", "marubozu, bougie pleine, volume, strong candle")


def tweezer(df, n=10, tol=0.05):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n, u = max(2, int(n)), tol * atr(df, 14)
    o1, c1, h1, l1 = _back(o), _back(c), _back(h), _back(low)
    return _side((np.abs(low - l1) <= u) & (c1 < o1) & (c > o) & (np.minimum(low, l1) <= S(low).rolling(n).min().to_numpy()),
                 (np.abs(h - h1) <= u) & (c1 > o1) & (c < o) & (np.maximum(h, h1) >= S(h).rolling(n).max().to_numpy()))


sig("TWEEZER", "Tweezer Top and Tweezer Bottom", P, {"n": 10, "tol": 0.05}, tweezer, "Repère deux bougies opposées qui butent sur le même niveau au bout d'un mouvement.",
    "Un 1 marque un double appui sur un creux, un -1 un double rejet sur un sommet.", T_ATR + """side = 1 si valeur absolue(low[i] - low[i-1]) <= tol * ATR(14)[i], close[i-1] < open[i-1], close[i]
    > open[i] et le plus petit
    des deux low est le plus bas low des n barres i-n+1 à i. side = -1 si valeur absolue(high[i] - high[i-1]) <= tol * ATR(14)[i], close[i-1] > open[i-1], close[i] < open[i] et le plus grand des
    deux high est le plus
    haut high des n barres i-n+1 à i.""", "pince, pincettes, tweezer top, tweezer bottom, sommet en pince")


@njit(cache=True)
def _legs_count(h, low, top, bot):
    m = len(h)
    a, b = np.zeros(m), np.zeros(m)
    x = y = 0.0
    p = q = False
    for i in range(1, m):
        if h[i] >= top[i]:
            x, p = 0.0, False
        elif h[i] < h[i - 1]:
            p = True
        elif h[i] > h[i - 1] and p:
            x, p = x + 1, False
        if low[i] <= bot[i]:
            y, q = 0.0, False
        elif low[i] > low[i - 1]:
            q = True
        elif low[i] < low[i - 1] and q:
            y, q = y + 1, False
        a[i], b[i] = x, y
    return a, b


def bar_count(df, n=20):
    h, low = col(df, "high", "low")
    n = max(2, int(n))
    return _legs_count(h, low, _back(S(h).rolling(n).max()), _back(S(low).rolling(n).min()))


T_COUNT = """Compte H, 0 au départ et non armé, à partir de la barre 1 : si high[i] >= plus haut high des n barres i-n à i-1, le compte revient à 0 et se désarme. Sinon, si high[i] < high[i-1], il
    s'arme. Sinon, si
high[i] > high[i-1] et qu'il est armé, il augmente de 1 et se désarme. Compte L en miroir : retour à 0 et désarmé si low[i] <= plus bas low des n barres i-n à i-1, armé si low[i] > low[i-1], plus
    1 et désarmé si
low[i] < low[i-1] alors qu'il est armé. Tant que la fenêtre de n barres est incomplète, le retour à 0 n'a pas lieu. """
put("BARCOUNT", "High 1, High 2, Low 1, Low 2 Count", B, {"n": 20}, ("high_count", "low_count"), bar_count, "Compte les tentatives de reprise pendant un repli, à la hausse et à la baisse.",
    "Un compte haut de 2 est la deuxième tentative de reprise de la hausse, souvent la plus suivie.", T_COUNT + "Les deux sorties sont les valeurs des comptes après la barre i.",
    "h1, h2, l1, l2, al brooks, high 2, low 2, comptage de barres, bar counting", None, bounds=(0, None))


def second_entry(df, n=20):
    a, b = bar_count(df, n)
    c = col(df, "close")
    m = ema(c, n)
    return _side((a == 2) & (_back(a) == 1) & (c > m), (b == 2) & (_back(b) == 1) & (c < m))


sig("SECONDENTRY", "Second Entry (High 2 and Low 2)", P, {"n": 20}, second_entry, "Repère la deuxième tentative de reprise d'un repli dans le sens de la moyenne mobile.",
    "Un 1 marque un High 2 dans une hausse, un -1 un Low 2 dans une baisse.", T_COUNT + T_EMA + """side = 1 si le compte H passe de 1 à 2 à la barre i et close > EMA(n) des clôtures. side = -1 si
    le compte L passe de 1 à 2 et
    close < EMA(n). n vaut au moins 2.""", "high 2, low 2, h2, l2, al brooks, deuxième entrée, second entry")


def always_in(df, n=20):
    o, h, low, c = col(df, "open", "high", "low", "close")
    m, big = ema(c, n), np.abs(c - o) >= 0.5 * (h - low)
    up, dn = big & (c > o) & (c > m), big & (c < o) & (c < m)
    s = _side(up & np.r_[False, up[:-1]] & (c > _back(c)), dn & np.r_[False, dn[:-1]] & (c < _back(c)))[0]
    return S(np.where(s != 0, s, NAN)).ffill().fillna(0).to_numpy("float64"),


sig("ALWAYSIN", "Always-In Direction", C, {"n": 20}, always_in, "Donne le sens dans lequel un trader toujours en position devrait se trouver.",
    "Il reste à 1 ou à -1 jusqu'à ce que deux bougies franches de suite disent le contraire.", T_EMA + """Bougie franche haussière : valeur absolue(close - open) >= 0.5 * (high - low), close >
    open et close > EMA(n) des clôtures.
    Bougie franche baissière : même taille, close < open et close < EMA(n). Le sens passe à 1 quand les barres i-1 et i sont franches haussières et close[i] > close[i-1], à -1 quand elles sont
    franches baissières et
    close[i] < close[i-1]. Il garde sa valeur entre deux changements et vaut 0 avant le premier. Règle fixe tirée des livres d'Al Brooks, qui la laisse au jugement.""",
    "always in, toujours en position, al brooks, direction", ("signed",))


def barb_wire(df, n=3):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n = max(2, int(n))
    both = S(h).rolling(n).min() - S(low).rolling(n).max()
    usual = S(h - low).rolling(n).mean()
    doji = S((np.abs(c - o) <= 0.25 * (h - low)).astype("float64")).rolling(n).max()
    return ((both >= 0.5 * usual) & (usual > 0) & (doji > 0)).astype("float64").to_numpy(),


put("BARBWIRE", "Barb Wire", B, {"n": 3}, ("hit",), barb_wire, "Repère plusieurs barres qui se chevauchent largement, dont au moins un doji.",
    "Un 1 signale une zone de désordre où les cassures échouent souvent.", """Sur les n barres i-n+1 à i (n au moins 2) : partie commune = plus petit high - plus grand low. Taille moyenne =
    moyenne de high - low.
    hit = 1 si la taille moyenne est positive, si la partie commune >= 0.5 * taille moyenne et si au moins une des n barres a valeur absolue(close - open) <= 0.25 * (high - low). Sinon 0.""",
    "fil barbelé, barbwire, al brooks, congestion, range serré", None, bounds=(0, 1))


# ================================================================ named setups

def _adx(df):
    x = col(df, "high", "low", "close")
    return talib.ADX(*x, 14), talib.PLUS_DI(*x, 14), talib.MINUS_DI(*x, 14)


def eighty_twenty(df):
    b, k = _day_parts(df)
    c, g = col(df, "close"), df.groupby(k)
    h, low, size = b["high"], b["low"], b["high"] - b["low"]
    a, z = _div(b["open"] - low, size), _div(b["close"] - low, size)
    buy, sell = _back((a >= .8 - TINY) & (z <= .2 + TINY)) == 1, _back((a <= .2 + TINY) & (z >= .8 - TINY)) == 1
    top, bot = _spread(h.shift(), k), _spread(low.shift(), k)
    return _side(_first(buy[k] & (g["low"].cummin().to_numpy() < bot) & (c > bot), k), _first(sell[k] & (g["high"].cummax().to_numpy() > top) & (c < top), k))


sig("EIGHTYTWENTY", "80-20 Setup", P, {}, eighty_twenty, "Repère la fausse cassure qui suit une journée partie d'un bout et finie à l'autre bout de son amplitude.",
    "Un 1 marque la reprise du plus bas de la veille, un -1 la perte de son plus haut.", T_DAY + """Pour le jour précédent, de plus haut H, plus bas B, premier open O et dernier close K : a =
    (O-B)/(H-B), z = (K-B)/(H-B).
    side = 1 à la première barre du jour où a >= 0.8, z <= 0.2, le plus bas low du jour jusqu'à i est strictement sous B et close[i] > B. side = -1 à la première barre du jour où a <= 0.2, z >=
    0.8, le plus haut
    high du jour jusqu'à i est strictement au-dessus de H et close[i] < H. Rien si H = B. La distance minimale en ticks de la règle d'origine est laissée de côté.""",
    "80-20, eighty twenty, raschke, street smarts, 80/20")


def anti(df, n=7, smooth=4, slow=10):
    h, low, c = col(df, "high", "low", "close")
    n, smooth, slow = max(2, int(n)), max(1, int(smooth)), max(2, int(slow))
    top, bot = S(h).rolling(n).max().to_numpy(), S(low).rolling(n).min().to_numpy()
    raw = 100 * _div(c - bot, top - bot)
    k = _mean(raw, smooth)
    k, d = np.round(k, 8), np.round(_mean(k, slow), 8)
    k1, k2, d1 = _back(k), _back(k, 2), _back(d)
    return _side((d > d1) & (k1 < k2) & (k > k1), (d < d1) & (k1 > k2) & (k < k1))


@njit(cache=True)
def _mean(x, n):
    """Plain moving average, without running sums: a missing value only spoils its own window."""
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        s = 0.0
        for j in range(i - n + 1, i + 1):
            s += x[j]
        out[i] = s / n
    return out


sig("ANTI", "Anti Setup", P, {"n": 7, "smooth": 4, "slow": 10}, anti, "Repère un crochet du stochastique rapide dans le sens du stochastique lent.",
    "Un 1 marque une reprise dans une pente montante, un -1 dans une pente descendante.", """brut = 100 * (close - plus bas low de n barres) / (plus haut high de n barres - plus bas low de n
    barres), barre i comprise, absent si le
    dénominateur est nul. K = moyenne simple de smooth valeurs de brut, D = moyenne simple de slow valeurs de K (absentes si une valeur manque), puis K et D arrondies à 8 décimales.
    side = 1 si D[i] > D[i-1], K[i-1] < K[i-2] et K[i]
    > K[i-1].
    side = -1 si D[i] < D[i-1], K[i-1] > K[i-2] et K[i] < K[i-1]. Réglages d'origine de Linda Raschke : 7, 4, 10.""", "anti, raschke, street smarts, stochastic hook, crochet du stochastique")


def pinball(df, n=3, low=30.0, high=70.0):
    h, l, c = col(df, "high", "low", "close")
    x = _back(after(talib.RSI, np.r_[NAN, np.diff(c)], max(2, int(n))))
    return _side((x < low) & (c > _back(h)), (x > high) & (c < _back(l)))


sig("PINBALLBREAK", "Momentum Pinball Entry", P, {"n": 3, "low": 30.0, "high": 70.0}, pinball, "Repère un élan à bout de souffle, puis la première barre qui repart dans l'autre sens.",
    "Un 1 marque une reprise après un excès de baisse, un -1 une rechute après un excès de hausse.", """m[i] = close[i] - close[i-1] à partir de la barre 1. x = RSI de Wilder de n barres (au moins
    2) calculé sur m : variations de m à
    partir de la barre 2, première valeur à la barre n+1 avec les moyennes simples des n premières hausses et des n premières baisses, puis (précédent * (n-1) + valeur) / n, x = 100 * hausses /
    (hausses + baisses), 0 si
    leur somme est nulle. side = 1 si x[i-1] < low et close[i] > high[i-1] (le high de la barre). side = -1 si x[i-1] > high (le seuil) et close[i] < low[i-1] (le low de la barre). L'auteure
    attend la cassure de la première heure du
    lendemain, remplacée ici par celle de la barre précédente.""", "momentum pinball, raschke, lbr rsi, flipper, street smarts")


def triple_screen(df, factor=5):
    c, v = col(df, "close", "volume")
    k = max(1, int(factor))
    x = ema(c, 12 * k) - ema(c, 26 * k)
    hist = x - ema(x, max(2, 9 * k))
    force = ema(np.r_[NAN, np.diff(c)] * v, 2)
    h1 = _back(hist)
    return _side((hist > h1) & (force < 0), (hist < h1) & (force > 0))


sig("TRIPLESCREEN", "Elder Triple Screen", C, {"factor": 5}, triple_screen, "Croise la marée, lue sur un MACD très lent, avec la vague contraire, lue sur l'indice de force.",
    "Un 1 autorise un achat sur repli dans une marée montante, un -1 une vente sur rebond dans une marée descendante.", T_EMA + """L'unité de temps supérieure est imitée en multipliant les
    périodes par factor. ligne = EMA(12*factor) -
    EMA(26*factor) des clôtures, histogramme = ligne - EMA(9*factor) de la ligne (cette EMA démarre par la moyenne des 9*factor premières valeurs présentes de la ligne). force = EMA(2) de
    (close[i] - close[i-1]) * volume[i], qui démarre à la barre 1. side = 1 si histogramme[i] > histogramme[i-1] et force < 0, side = -1 si histogramme[i] < histogramme[i-1] et force > 0.""",
    "elder, triple écran, triple screen, trois écrans, alexander elder", ("signed",))


def smash(df):
    h, low, c = col(df, "high", "low", "close")
    return _side((_back(c) < _back(low, 2)) & (h > _back(h)), (_back(c) > _back(h, 2)) & (low < _back(low)))


sig("SMASHDAY", "Smash Day Reversal", P, {}, smash, "Repère une clôture au-delà de toute la barre d'avant, aussitôt démentie par la barre suivante.",
    "Un 1 marque le retournement d'une cassure baissière, un -1 celui d'une cassure haussière.", """side = 1 si close[i-1] < low[i-2] et high[i] > high[i-1]. side = -1 si close[i-1] > high[i-2] et
    low[i] < low[i-1].
    Règle de Larry Williams, sans son filtre de tendance.""", "smash day, larry williams, naked close, clôture nue")


def hidden_smash(df):
    h, low, c = col(df, "high", "low", "close")
    z, c1, c2 = _back(_div(c - low, h - low)), _back(c), _back(c, 2)
    return _side((c1 > c2) & (z <= .25 + TINY) & (h > _back(h)), (c1 < c2) & (z >= .75 - TINY) & (low < _back(low)))


sig("HIDDENSMASH", "Hidden Smash Day", P, {}, hidden_smash, "Repère une barre qui progresse mais clôture à l'opposé de son amplitude, démentie par la suivante.",
    "Un 1 marque une reprise après une fausse faiblesse, un -1 une rechute après une fausse force.", """z = (close - low)/(high - low) de la barre i-1, absent si high = low. side = 1 si close[i-1]
    > close[i-2], z <= 0.25 et high[i] > high[i-1]. side = -1 si close[i-1] < close[i-2], z >= 0.75 et low[i] < low[i-1]. Règle de Larry Williams, sans son filtre facultatif sur l'ouverture.""",
    "hidden smash day, smash day caché, larry williams")


@njit(cache=True)
def _hold(enter, leave):
    """Position opened by `enter` (1 or -1) when flat, closed by `leave` (1 closes a long, -1 a short, 2 both)."""
    out, s = np.zeros(len(enter)), 0.0
    for i in range(len(enter)):
        if s != 0 and (leave[i] == s or leave[i] == 2):
            s = 0.0
        elif s == 0:
            s = enter[i]
        out[i] = s
    return out


def double_seven(df, n=7, trend=200):
    c, n = col(df, "close"), max(2, int(n))
    x = S(c)
    ok = apart(c, roll(c, max(2, int(trend)))) > 0
    return _hold((ok & (c <= x.rolling(n).min().to_numpy())).astype("float64"), (c >= x.rolling(n).max().to_numpy()).astype("float64")),


sig("DOUBLESEVEN", "Double Seven", C, {"n": 7, "trend": 200}, double_seven, "Suit la méthode qui achète la plus basse clôture de sept barres et revend la plus haute.",
    "À 1 la méthode est en position, à 0 elle attend, et elle ne vend jamais à découvert.", T_SMA + """État 0 au départ. S'il vaut 1 et que close[i] >= plus haute clôture des n barres i-n+1 à i,
    il passe à 0. Sinon, s'il vaut 0, que
    close[i] > SMA(trend) des clôtures et que close[i] <= plus basse clôture des n barres i-n+1 à i, il passe à 1. side est l'état après la barre i. Règle de Larry Connors.""",
    "double 7, double seven, double sevens, connors, 7 jours", ("signed",))


def r_three(df, n=2, trend=200):
    c = col(df, "close")
    x, m = talib.RSI(c, max(2, int(n))), apart(c, roll(c, max(2, int(trend))))
    a, b, d = _back(x), _back(x, 2), _back(x, 3)
    fall, rise = (x < a) & (a < b) & (b < d), (x > a) & (a > b) & (b > d)
    enter = _side((m > 0) & fall & (d < 60) & (x < 10), (m < 0) & rise & (d > 40) & (x > 90))[0]
    return _hold(enter, np.where(x > 70, 1.0, np.where(x < 30, -1.0, 0.0))),


sig("R3", "R3 Mean Reversion", C, {"n": 2, "trend": 200}, r_three, "Suit la méthode R3, qui achète un RSI très court tombé trois fois de suite dans une hausse.",
    "À 1 la méthode est acheteuse, à -1 vendeuse, à 0 elle attend.", T_SMA + """x = RSI de Wilder de n barres sur les clôtures : première valeur à la barre n avec les moyennes simples des n
    premières hausses et baisses, puis
    (précédent * (n-1) + valeur)/n, x = 100 * hausses/(hausses + baisses), 0 si la somme est nulle. État 0 au départ. À chaque barre, si l'état est 1 et x > 70, ou -1 et x < 30, il passe à 0.
    Sinon, s'il vaut 0 : il passe à 1 si
    close > SMA(trend), x[i] < x[i-1] < x[i-2] < x[i-3], x[i-3] < 60 et x[i] < 10. Il passe à -1 si close < SMA(trend), x[i] > x[i-1] > x[i-2] > x[i-3], x[i-3] > 40 et x[i] > 90. side est l'état
    après la barre i.
    Règle de Larry Connors.""", "r3, connors, rsi 2, retour à la moyenne", ("signed",))


def multi_down(df, trend=200, short=5):
    c = col(df, "close")
    k, x = max(2, int(short)), S(c)
    m, s = x.rolling(max(2, int(trend))).mean().to_numpy(), x.rolling(k).mean().to_numpy()
    dn, up = ((S(z.astype("float64")).where(x.diff().notna())).rolling(k).sum().to_numpy() for z in (x.diff() < 0, x.diff() > 0))
    a, b = apart(c, m), apart(c, s)
    return _side((a > 0) & (b < 0) & (dn >= k - 1), (a < 0) & (b > 0) & (up >= k - 1))


sig("MULTIDOWN", "Multiple Days Down", C, {"trend": 200, "short": 5}, multi_down, "Repère un repli presque continu dans une hausse de fond, ou l'inverse.",
    "Un 1 marque une hausse de fond après quatre baisses sur cinq barres, un -1 le cas contraire.", T_SMA + """k = short (au moins 2). baisses et hausses = nombre de barres, parmi les k dernières,
    dont la clôture est strictement sous
    (au-dessus de) la clôture précédente, absent avant la barre k. side = 1 si close > SMA(trend), close < SMA(k) et baisses >= k-1. side = -1 si close < SMA(trend), close > SMA(k) et hausses >=
    k-1.
    Règle de Larry Connors.""", "multiple days down, mdd, mdu, connors, repli de plusieurs jours, buy the dip")


@njit(cache=True)
def _first_pull(h, low, c, m, top, bot):
    out, s, armed = np.zeros(len(c)), 0, False
    for i in range(len(c)):
        x = 1 if c[i] > top[i] else -1 if c[i] < bot[i] else 0
        if x != 0 and x != s:
            s, armed = x, True
        elif armed and ((low[i] <= m[i] < c[i]) if s > 0 else (h[i] >= m[i] > c[i])):
            out[i], armed = s, False
    return out


def first_pullback(df, n=20):
    h, low, c = col(df, "high", "low", "close")
    n = max(2, int(n))
    return _first_pull(h, low, c, ema(c, n), _back(S(h).rolling(n).max()), _back(S(low).rolling(n).min())),


sig("FIRSTPULLBACK", "First Pullback after a Breakout", P, {"n": 20}, first_pullback, "Repère le premier retour sur la moyenne mobile après un changement de tendance.",
    "Un 1 marque le premier repli d'une nouvelle hausse, un -1 le premier rebond d'une nouvelle baisse.", T_EMA + """top et bot = plus haut high et plus bas low des n barres i-n à i-1. Régime 0 au
    départ. Si close > top le sens du jour est 1,
    si close < bot il est -1. Quand le sens du jour est différent de 0 et du régime en place, il devient le régime, on s'arme, et la barre ne donne pas de signal. Sinon, si on est armé : régime 1
    avec low <= EMA(n) et close > EMA(n) donne
    side = 1, régime -1 avec high >= EMA(n) et close < EMA(n) donne side = -1, et on se désarme jusqu'au prochain changement de régime.""",
    "premier repli, first pullback, first cross, premier retour")


def _bands(c, n, mult):
    m, d = roll(c, max(2, int(n))), _sd(c, max(2, int(n)))
    return m, m + mult * d, m - mult * d


T_BB = """Bandes de Bollinger : moyenne simple des n dernières clôtures plus ou moins mult * écart-type de population (ddof 0) de ces clôtures. Un prix à 1e-9 fois une bande au plus
    compte comme égal à elle. """


def bb_w(df, swing=3, n=20, mult=2.0):
    p, x, t, e = _swings(df, swing)
    c = col(df, "close")
    _, up, dn = _bands(c, n, mult)
    a, b = np.maximum(x[0], 0), np.maximum(x[2], 0)
    return _once((t < 0) & (apart(p[2], dn[b]) < 0) & (apart(p[0], dn[a]) > 0) & (c > p[1]), (t > 0) & (apart(p[2], up[b]) > 0) & (apart(p[0], up[a]) < 0) & (c < p[1]), e),


sig("BBWM", "Bollinger W Bottom and M Top", P, {"swing": 3, "n": 20, "mult": 2.0}, bb_w, "Repère un double creux dont le premier perce la "
    "bande de Bollinger et le second reste dedans, ou l'inverse.",
    "Un 1 marque la fin d'un creux en W, un -1 la fin d'un sommet en M.", T_ALT.replace("i-n", "i-swing").replace("i-2n", "i-2*swing").replace("barre 2n", "barre 2*swing") + T_BB + """side = 1 si
    p0 est un point bas, p2 < bande basse à la barre x2,
    p0 > bande basse à la barre x0 et close[i] > p1. side = -1 si p0 est un point haut, p2 > bande haute à la barre x2, p0 < bande haute à la barre x0 et close[i] < p1. """ + T_ONCE,
    "w bottom, m top, creux en w, sommet en m, bollinger w, john bollinger")


def squeeze_break(df, n=20, mult=2.0, window=100, wait=5):
    c = col(df, "close")
    m, up, dn = _bands(c, n, mult)
    w = S(_div(up - dn, m))
    calm = (w <= w.rolling(max(2, int(window))).min() + 1e-12).astype("float64").rolling(max(1, int(wait))).max().shift().to_numpy() > 0
    x, y = apart(c, up), apart(c, dn)
    return _side(calm & (x > 0) & (_back(x) <= 0), calm & (y < 0) & (_back(y) >= 0))


sig("SQUEEZEBREAK", "Bollinger Squeeze Breakout", "Volatility Indicators", {"n": 20, "mult": 2.0, "window": 100, "wait": 5}, squeeze_break,
    "Repère la sortie d'une bande de Bollinger juste après son resserrement le plus fort.", "Un 1 marque une sortie par le haut après le calme, un -1 une sortie par le bas.", T_BB + """largeur =
    (haute - basse)/moyenne.
    La barre j est calme si sa largeur est inférieure ou égale à la plus petite largeur des window barres j-window+1 à j (toutes présentes). Il faut au moins une barre calme parmi les wait barres
    i-wait à i-1.
    side = 1 si de plus close[i] > haute[i] et close[i-1] <= haute[i-1]. side = -1 si close[i] < basse[i] et close[i-1] >= basse[i-1].
    Deux largeurs qui diffèrent de moins de 1e-12 sont comptées égales.""",
    "squeeze, bollinger squeeze, compression, cassure de bollinger, resserrement des bandes")


def _day_levels(df):
    b, k = _day_parts(df)
    return k, _spread(b["high"].shift(), k), _spread(b["low"].shift(), k)


def monday_reversal(df):
    k, top, bot = _day_levels(df)
    c, g = col(df, "close"), df.groupby(k)
    on = (period(df, "day").dt.day_of_week == 0).to_numpy()
    return _side(_first(on & (g["low"].cummin().to_numpy() < bot) & (c > bot), k), _first(on & (g["high"].cummax().to_numpy() > top) & (c < top), k))


sig("MONDAYREVERSAL", "Monday Reversal", P, {}, monday_reversal, "Repère un lundi qui dépasse l'extrême du jour précédent puis revient dedans.",
    "Un 1 marque un faux départ à la baisse le lundi, un -1 un faux départ à la hausse.", T_DAY + """H et B = plus haut et plus bas du jour précédent. Le lundi seulement : side = 1 à la première
    barre du jour où le plus bas low du jour jusqu'à i est
    strictement sous B et close[i] > B. side = -1 à la première barre du jour où le plus haut high du jour jusqu'à i est strictement au-dessus de H et close[i] < H.""",
    "lundi, monday reversal, retournement du lundi")


def turnaround(df):
    b, k = _day_parts(df)
    d = period(df, "day").groupby(k).first()
    c, dow = b["close"], d.dt.day_of_week
    hit = (dow == 1) & (dow.shift() == 0) & ((d - d.shift()).dt.days == 1) & (c.shift() < c.shift(2))
    return _spread(hit.astype("float64"), k),


sig("TURNTUESDAY", "Turnaround Tuesday", "Time", {}, turnaround, "Signale le mardi qui suit un lundi de baisse.",
    "À 1 toute la journée du mardi quand le lundi a clôturé plus bas que le jour d'avant.", T_DAY + """side = 1 sur toutes les barres d'un mardi si le jour précédent présent dans les données est
    le lundi de la veille et si la dernière
    clôture de ce lundi est strictement sous la dernière clôture du jour présent d'avant.""", "turnaround tuesday, mardi, retournement du mardi, effet mardi", ("signed",))


def cooper_180(df):
    h, low, c = col(df, "high", "low", "close")
    z = np.round(_div(c - low, h - low), 9)
    z1, a, b = _back(z), apart(c, S(c).rolling(10).mean().to_numpy()), apart(c, S(c).rolling(50).mean().to_numpy())
    return _side((z1 <= .25) & (z >= .75) & (a > 0) & (b > 0), (z1 >= .75) & (z <= .25) & (a < 0) & (b < 0))


sig("COOPER180", "180 Reversal in a Trend", P, {}, cooper_180, "Repère deux barres opposées, l'une finie tout en bas, l'autre tout en haut, dans le sens de la tendance.",
    "Un 1 marque une reprise dans une hausse, un -1 une rechute dans une baisse.", T_SMA + """z = (close - low)/(high - low) arrondi à 9 décimales, absent si high = low.
    side = 1 si z[i-1] <= 0.25, z[i] >= 0.75, close > SMA(10) et close > SMA(50) des clôtures.
    side = -1 si z[i-1] >= 0.75, z[i] <= 0.25, close < SMA(10) et close < SMA(50). Règle de Jeff Cooper.""", "180, one eighty, jeff cooper, hit and run")


def cooper_1234(df, level=30.0):
    h, low, c = col(df, "high", "low", "close")
    a, u, d = (_back(x) for x in _adx(df))
    H, B = [_back(h, k) for k in range(1, 5)], [_back(low, k) for k in range(1, 5)]
    return _side((a > level) & (u > d) & (B[0] < B[1]) & (B[1] < B[2]) & (B[2] < B[3]) & (c > H[0]), (a > level) & (u < d) & (H[0] > H[1]) & (H[1] > H[2]) & (H[2] > H[3]) & (c < B[0]))


sig("COOPER1234", "1-2-3-4 Pullback", P, {"level": 30.0}, cooper_1234, "Repère trois barres de repli de suite dans une tendance forte, puis la reprise.",
    "Un 1 marque la reprise d'une hausse, un -1 la reprise d'une baisse.", T_ADX + """side = 1 si ADX[i-1] > level, +DI[i-1] > -DI[i-1], low[i-1] < low[i-2] < low[i-3] < low[i-4] et close[i] >
    high[i-1].
    side = -1 si ADX[i-1] > level, +DI[i-1] < -DI[i-1], high[i-1] > high[i-2] > high[i-3] > high[i-4] et close[i] < low[i-1]. Règle de Jeff Cooper, qui demande un ADX au-dessus de 30.""",
    "1-2-3-4, 1234, jeff cooper, hit and run, trois barres de repli")


def lizard(df, n=10):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n = max(2, int(n))
    a, z = _div(o - low, h - low), _div(c - low, h - low)
    return _side((a >= .75 - TINY) & (z >= .75 - TINY) & (low < _back(S(low).rolling(n).min())), (a <= .25 + TINY) & (z <= .25 + TINY) & (h > _back(S(h).rolling(n).max())))


sig("LIZARD", "Lizard Bar", P, {"n": 10}, lizard, "Repère une barre qui plonge à un nouvel extrême mais ouvre et clôture à l'autre bout.",
    "Un 1 marque un rejet du plus bas, un -1 un rejet du plus haut.", """a = (open - low)/(high - low), z = (close - low)/(high - low). side = 1 si a >= 0.75, z >= 0.75 et low[i] < plus bas low
    des n barres i-n à i-1.
    side = -1 si a <= 0.25, z <= 0.25 et high[i] > plus haut high des n barres i-n à i-1. Rien si high = low. Règle de Jeff Cooper.""", "lizard, lézard, jeff cooper, hit and run")


def expansion(df, n=40, width=9):
    h, low = col(df, "high", "low")
    n, r = max(2, int(n)), S(h - low)
    wide = (r >= r.rolling(max(2, int(width))).max() - TINY * h).to_numpy()
    top, bot = h > _back(S(h).rolling(n).max()), low < _back(S(low).rolling(n).min())
    return _side(wide & top & ~bot, wide & bot & ~top)


sig("EXPANSION", "Expansion Breakout", P, {"n": 40, "width": 9}, expansion, "Repère un nouvel extrême de deux mois fait par la plus grande barre des neuf dernières.",
    "Un 1 marque une cassure énergique par le haut, un -1 par le bas.", """Taille = high - low. Grande barre : taille[i] supérieure ou égale à la plus grande taille des width barres i-width+1 à i.
    haut = high[i] > plus haut high des n barres
    i-n à i-1, bas = low[i] < plus bas low des n barres i-n à i-1. side = 1 si grande barre, haut et pas bas. side = -1 si grande barre, bas et pas haut. Règle de Jeff Cooper, écrite pour des
    barres d'un jour.""",
    "expansion breakout, jeff cooper, cassure avec expansion, range expansion")


@njit(cache=True)
def _bow(h, low, c, up, dn, wait):
    m = len(c)
    out, s, pulled, last_up, last_dn = np.zeros(m), 0, False, -10**9, -10**9
    for i in range(1, m):
        if s != 0 and not (up[i] if s > 0 else dn[i]):
            s = 0
        if s != 0:
            if pulled and ((c[i] > h[i - 1]) if s > 0 else (c[i] < low[i - 1])):
                out[i], s = s, 0
            elif (h[i] < h[i - 1] and low[i] < low[i - 1]) if s > 0 else (h[i] > h[i - 1] and low[i] > low[i - 1]):
                pulled = True
        elif up[i] and not up[i - 1] and i - last_dn <= wait:
            s, pulled = 1, False
        elif dn[i] and not dn[i - 1] and i - last_up <= wait:
            s, pulled = -1, False
        if up[i]:
            last_up = i
        if dn[i]:
            last_dn = i
    return out


def bow_tie(df, wait=6):
    h, low, c = col(df, "high", "low", "close")
    a, b, d = S(c).rolling(10).mean().to_numpy(), ema(c, 20), ema(c, 30)
    return _bow(h, low, c, (a > b) & (b > d), (a < b) & (b < d), max(1, int(wait))),


sig("BOWTIE", "Bow Tie Reversal", P, {"wait": 6}, bow_tie, "Repère trois moyennes qui se croisent ensemble comme un nœud papillon, puis le premier repli et sa reprise.",
    "Un 1 marque le départ possible d'une hausse, un -1 celui d'une baisse.", T_SMA + T_EMA + """Ordre haussier : SMA(10) > EMA(20) > EMA(30) des clôtures, ordre baissier : l'inverse, strictement.
    Aucun suivi au départ, calcul à partir de la barre 1.
    À chaque barre : 1) si un suivi haussier (baissier) est en cours et que l'ordre haussier (baissier) n'est plus vrai, on l'abandonne. 2) Si un suivi est encore en cours : si un repli a déjà été
    vu sur une barre précédente et
    que close[i] > high[i-1] (close[i] < low[i-1] pour un suivi baissier), side = 1 (-1) et le suivi se termine. Sinon, si high[i] < high[i-1] et low[i] < low[i-1] (les deux strictement plus hauts
    pour un suivi baissier), le repli
    est vu. 3) S'il n'y avait pas de suivi après l'étape 1 : un suivi haussier commence, sans repli vu, si l'ordre haussier est vrai à i, faux à i-1, et si l'ordre baissier a été vrai pour la
    dernière fois il y a au plus wait
    barres (de i-wait à i-1). Suivi baissier en miroir. Règle de Dave Landry.""", "nœud papillon, bow tie, bowtie, dave landry, croisement de moyennes")


# ================================================================ ICT and Smart Money Concepts

def _swept(top, bot, df):
    """Each level can be swept once, and comes back when its value changes."""
    a, b = (np.where(x != _back(x), x, NAN) for x in (top, bot))
    return smc._sweeps(*col(df, "high", "low", "close"), a, b),


T_SWEEP = """Chaque niveau s'arme à la barre où sa valeur apparaît ou change, et reste armé jusqu'à son premier dépassement. Dépassement du bas : low[i] < niveau bas. Si en plus close[i] > niveau
    bas, il donne +1. Dépassement du haut :
high[i] > niveau haut. Si en plus close[i] < niveau haut, il donne -1. Un niveau dépassé est désarmé, qu'il ait donné un signal ou non. side est la somme des deux. """


sig("LONDONSWEEP", "London Range Sweep", I, {}, lambda df: _swept(*concepts._hours(2, 5)(df), df), "Repère le premier dépassement de la session de Londres quand la barre clôture de nouveau dedans.",
    "Un 1 marque une prise de liquidité sous Londres, un -1 au-dessus de Londres.", T_NY + """Niveaux : plus haut high et plus bas low des barres dont l'heure est de 2:00 compris à 5:00 non
    compris le même jour. Ils sont connus à la première barre
    qui n'est plus dans cette plage (ou qui est d'un autre jour) et restent en vigueur jusqu'à la fin de la plage suivante. """ + T_SWEEP,
    "sweep de londres, london high, london low, liquidité de londres")


@njit(cache=True)
def _moved(x, y):
    """Two missing values in a row are not a change."""
    return x != y and not (np.isnan(x) and np.isnan(y))


@njit(cache=True)
def _amd(o, h, low, c, x, top, bot):
    m = len(c)
    phase, side = np.zeros(m), np.zeros(m)
    f, s, t = 0, 0, 0
    for i in range(m):
        if x[i] >= 20 or (i and (_moved(top[i], top[i - 1]) or _moved(bot[i], bot[i - 1]))):
            f, s, t = 1, 0, 0
        if x[i] < 20 and f > 0 and top[i] >= bot[i]:
            if f == 1:
                a, b = h[i] > top[i], low[i] < bot[i]
                if a or b:
                    f, t = 2, (1 if a and not b else -1 if b and not a else -1 if c[i] >= o[i] else 1)
            if f == 2:
                if t > 0 and c[i] < bot[i]:
                    f, s = 3, -1
                elif t < 0 and c[i] > top[i]:
                    f, s = 3, 1
        phase[i], side[i] = f, s
    return phase, side


def amd(df):
    return _amd(*col(df, "open", "high", "low", "close"), clock(df), *smc.asian_range(df))


put("AMDPHASE", "Accumulation, Manipulation, Distribution", I, {}, ("phase", "side"), amd, "Suit les trois temps de la journée, le range d'Asie, le faux départ, puis le vrai mouvement.",
    "Phase 1 pour l'accumulation, 2 pour la manipulation, 3 pour la distribution avec son sens.", T_NY + """Range d'Asie : plus haut high et plus bas low des barres d'heure >= 20:00 d'un même
    jour, connus à la première barre qui n'est plus dans cette plage (ou
    d'un autre jour) et gardés jusqu'à la fin de la plage suivante. Phase 0 au départ. À chaque barre d'heure >= 20:00, ou quand le haut ou le bas du range change par rapport à la barre d'avant
    (passer d'absent à connu ou l'inverse est un
    changement, deux valeurs absentes de suite n'en sont pas un),
    phase = 1 et side = 0. Ensuite, si l'heure est < 20:00, que la phase n'est pas 0 et que le range est connu : en phase 1, si high > haut ou low < bas, phase = 2 et on retient le côté manipulé
    (haut ou bas, et si
    les deux sont dépassés sur la même barre, bas quand close >= open, sinon haut). En phase 2, sur la même barre ou plus tard, si le côté manipulé est le haut et close < bas, phase = 3 et side =
    -1. S'il est le bas et close > haut, phase = 3 et
    side = 1. Phase et side restent en place jusqu'à la remise à 1.""", "amd, power of 3, power of three, po3, accumulation manipulation distribution, pouvoir des trois", ("signed", 1),
    bounds=(-1, 3))


def unicorn(df, n=3):
    a, b = smc.breaker(df, n), smc.fvg_zone(df, 0.0)
    out = []
    for k in (0, 2):
        top, bot = np.minimum(a[k], b[k]), np.maximum(a[k + 1], b[k + 1])
        good = top > bot
        out += [np.where(good, top, NAN), np.where(good, bot, NAN)]
    return tuple(out)


T_BLOCK = T_BRK + T_ORIGIN + """Order blocks et breakers, à chaque barre dans cet ordre : 1) le breaker d'achat est supprimé si close < son bas, celui de vente si close > son haut. 2) Si close <
    bas de l'order block d'achat, celui-ci devient le breaker de
vente (mêmes bords) et disparaît. Si close > haut de l'order block de vente, celui-ci devient le breaker d'achat et
disparaît. 3) S'il y a une cassure à cette barre et une bougie d'origine, l'order block du sens de la
    cassure devient le high et le
low de sa bougie d'origine. """
put("UNICORN", "Unicorn Model Zone", I, {"n": 3}, ZONE, unicorn, "Trace la zone où un breaker et un fair value gap de même sens se recouvrent.",
    "Un retour du prix dans la zone d'achat ou de vente est le point surveillé par cette méthode.", T_BLOCK + T_FVG + """Le dernier gap haussier ouvert est gardé jusqu'à ce que low <= son bord
    bas, le dernier gap baissier ouvert jusqu'à ce que
    high >= son bord haut (cette suppression passe avant l'arrivée du nouveau gap de la barre). Zone d'achat : bull_top = min(haut du breaker d'achat, haut du gap haussier), bull_bottom = max(des
    deux bas), seulement si bull_top > bull_bottom, sinon absents.
    Zone de vente de même avec le breaker de vente et le gap baissier.""", "unicorn, licorne, breaker et fvg, ict unicorn, breaker fvg", None, True)


@njit(cache=True)
def _zones(c, side, top, bottom):
    """Keeps the last zone of each side until a close beyond it."""
    m = len(c)
    out, a = np.full((4, m), np.nan), np.full(4, np.nan)
    for i in range(m):
        if c[i] < a[1]:
            a[0] = a[1] = np.nan
        if c[i] > a[2]:
            a[2] = a[3] = np.nan
        if side[i] > 0:
            a[0], a[1] = top[i], bottom[i]
        elif side[i] < 0:
            a[2], a[3] = top[i], bottom[i]
        out[:, i] = a
    return out


@njit(cache=True)
def _failed(o, h, low, c, top, bot, s, n):
    """Candle at the origin of a swing that failed to go further, once the structure breaks the other way."""
    m = len(c)
    side, a, b = np.zeros(m), np.full(m, np.nan), np.full(m, np.nan)
    h1 = h0 = l1 = l0 = np.nan
    ih = il = 0
    for i in range(m):
        if not np.isnan(top[i]):
            h0, h1, ih = h1, top[i], i - n
        if not np.isnan(bot[i]):
            l0, l1, il = l1, bot[i], i - n
        if (s[i] < 0 and h1 < h0) or (s[i] > 0 and l1 > l0):
            k = ih if s[i] < 0 else il
            for j in range(k, max(0, k - 4 * n) - 1, -1):
                if s[i] * (c[j] - o[j]) < 0:
                    side[i], a[i], b[i] = s[i], h[j], low[j]
                    break
    return side, a, b


def _break_side(df, n):
    a, b, _ = smc.bos_choch(df, n)
    return a + b


def mitigation(df, n=5):
    n = max(1, int(n))
    o, h, low, c = col(df, "open", "high", "low", "close")
    return tuple(_zones(c, *_failed(o, h, low, c, *pivots(df, n), _break_side(df, n), n)))


put("MITIGATION", "Mitigation Blocks", I, {"n": 5}, ZONE, mitigation, "Trace la bougie à l'origine d'un sommet ou d'un creux qui n'a pas réussi à dépasser le précédent.",
    "Un retour dans la zone est surveillé dans le sens de la cassure qui a suivi l'échec.", T_BRK + """On garde à part les deux derniers pivots hauts h1 (dernier) et h0, et les deux derniers
    pivots bas l1 et l0, qui ne sont jamais oubliés.
    Cassure baissière à la barre i avec h1 < h0 : on part de la barre de l'extrême h1 et on recule d'au plus 4n barres jusqu'à la première bougie avec close > open. Son high et son low forment la
    zone de vente. Cassure haussière avec l1 > l0 :
    même recherche à partir de l1 d'une bougie avec close < open, qui forme la zone d'achat. Pas de zone si aucune bougie ne convient. """ + T_HOLD,
    "mitigation block, bloc de mitigation, failure swing", None, True)


def ob_volume(df, n=5, usual=20, mult=1.2):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    s, j = smc.origins(df, n)
    k = np.maximum(j, 0)
    busy = v > mult * _back(S(v).rolling(max(2, int(usual))).mean())
    return tuple(_zones(c, np.where((j >= 0) & busy[k], s, 0.0), h[k], low[k]))


put("OBVOLUME", "Order Blocks with Volume", I, {"n": 5, "usual": 20, "mult": 1.2}, ZONE, ob_volume, "Trace seulement les order blocks dont la bougie d'origine a un volume supérieur à l'habitude.",
    "Un retour dans la zone est surveillé dans le sens de la cassure, avec l'idée qu'un gros acteur y a laissé des ordres.", T_BRK + T_ORIGIN + """À chaque cassure, si le volume de la bougie
    d'origine j est strictement supérieur à
    mult * moyenne des volumes des barres j-usual à j-1, le high et le low de cette bougie forment la zone du sens de la cassure. """ + T_HOLD,
    "order block volume, volumized order block, bloc d'ordres volume, ob volume", None, True)


@njit(cache=True)
def _propel(h, low, c, s, j):
    m = len(c)
    side, a, b = np.zeros(m), np.full(m, np.nan), np.full(m, np.nan)
    z, born = np.full(4, np.nan), np.full(2, -1, np.int64)
    for i in range(m):
        if c[i] < z[1]:
            z[0] = z[1] = np.nan
        if c[i] > z[2]:
            z[2] = z[3] = np.nan
        if j[i] < 0:
            continue
        k = j[i]
        if s[i] > 0:
            if k > born[0] and z[1] <= low[k] <= z[0]:
                side[i], a[i], b[i] = 1, h[k], low[k]
            z[0], z[1], born[0] = h[k], low[k], k
        else:
            if k > born[1] and z[3] <= h[k] <= z[2]:
                side[i], a[i], b[i] = -1, h[k], low[k]
            z[2], z[3], born[1] = h[k], low[k], k
    return side, a, b


def propulsion(df, n=2):
    h, low, c = col(df, "high", "low", "close")
    return tuple(_zones(c, *_propel(h, low, c, *smc.origins(df, n))))


put("PROPULSION", "Propulsion Blocks", I, {"n": 2}, ZONE, propulsion, "Trace un order block né en touchant un order block plus ancien du même sens.",
    "La zone est surveillée comme un point de relance du mouvement déjà en cours.", T_BRK + T_ORIGIN + """Order block : à chaque cassure, le high et le low de la bougie d'origine forment l'order
    block du sens de la cassure, qui remplace le précédent.
    Il est supprimé si close passe strictement sous son bas (achat) ou au-dessus de son haut (vente), test fait avant la cassure de la barre. Propulsion d'achat : à une cassure haussière, l'order
    block d'achat précédent existe
    encore, la nouvelle bougie d'origine est strictement plus récente que la sienne, et le low de la nouvelle est entre les deux bords de l'ancien, bornes comprises. La zone est le high et le low
    de la nouvelle bougie. Propulsion de vente en miroir,
    avec le high de la nouvelle bougie. """ + T_HOLD, "propulsion block, bloc de propulsion, ict propulsion", None, True)


def inducement(df, n=10, small=2):
    t, s = smc.bos_choch(df, n)[2], smc.sweep(df, small)[0]
    return np.where(s == t, s, 0.0),


sig("INDUCEMENT", "Inducement", I, {"n": 10, "small": 2}, inducement, "Repère la prise d'un petit creux ou d'un petit sommet interne dans le sens de la grande structure.",
    "Un 1 marque le piège des petits acheteurs dans une structure haussière, un -1 l'inverse.", T_BRK + """La tendance est celle de ces cassures avec n. Petits pivots : même définition avec small
    à la place de n. On garde le dernier petit pivot haut et le dernier
    petit pivot bas, mis à jour avant le test. Si low[i] < petit bas, il est oublié, et il donne +1 si close[i] > petit bas. Si high[i] > petit haut, il est oublié, et il donne -1 si close[i] <
    petit haut. s est la somme des deux.
    side = s si s est égal à la tendance de la barre i, sinon 0.""", "inducement, idm, liquidité interne, piège, internal liquidity")


def implied_gap(df, n=20, mult=1.5):
    o, h, low, c = col(df, "open", "high", "low", "close")
    d = _back(smc._displaced(df, max(2, int(n)), mult))
    up3, dn3 = (low + np.minimum(o, c)) / 2, (h + np.maximum(o, c)) / 2
    up1, dn1 = _back((h + np.maximum(o, c)) / 2, 2), _back((low + np.minimum(o, c)) / 2, 2)
    bull, bear = (d > 0) & (low <= _back(h, 2)) & (up3 > up1), (d < 0) & (h >= _back(low, 2)) & (dn3 < dn1)
    return tuple(_zones(c, _side(bull, bear)[0], np.where(bull, up3, dn1), np.where(bull, up1, dn3)))


put("IMPLIEDFVG", "Implied Fair Value Gap", I, {"n": 20, "mult": 1.5}, ZONE, implied_gap, "Trace le déséquilibre caché entre les milieux "
    "des mèches quand une grande bougie ne laisse pas de vrai trou.",
    "Un retour dans la zone est surveillé dans le sens de la grande bougie.", """La bougie i-1 est grande si son corps, valeur absolue(close - open), est strictement supérieur à mult * moyenne des
    corps des n barres i-1-n à i-2 et au moins 0.6 * (high - low).
    Zone d'achat à la barre i : bougie i-1 grande et haussière, low[i] <= high[i-2] (pas de vrai gap), et haut = (low[i] + min(open[i], close[i]))/2 strictement supérieur à bas = (high[i-2] +
    max(open[i-2], close[i-2]))/2.
    Zone de vente : bougie i-1 grande et baissière, high[i] >= low[i-2], et bas = (high[i] + max(open[i], close[i]))/2 strictement inférieur à haut = (low[i-2] + min(open[i-2], close[i-2]))/2.
    """ + T_HOLD,
    "implied fvg, ifvg implicite, implied fair value gap, gap implicite", None, True)


@njit(cache=True)
def _first_gap(h, low, x, day, start):
    m = len(h)
    top, bot, side = np.full(m, np.nan), np.full(m, np.nan), np.zeros(m)
    a = b = np.nan
    s, done = 0, False
    for i in range(m):
        if i and day[i] != day[i - 1]:
            a = b = np.nan
            s, done = 0, False
        if i > 1 and not done and day[i - 1] == day[i] and x[i - 1] >= start:
            if low[i] > h[i - 2]:
                a, b, s, done = low[i], h[i - 2], 1, True
            elif h[i] < low[i - 2]:
                a, b, s, done = low[i - 2], h[i], -1, True
        top[i], bot[i], side[i] = a, b, s
    return top, bot, side


def first_gap(df, start=9.5):
    return _first_gap(*col(df, "high", "low"), clock(df), _number(ny(df).dt.floor("D")), float(start))


put("FIRSTGAP", "First Fair Value Gap of the Session", I, {"start": 9.5}, ("top", "bottom", "side"), first_gap, "Trace le premier fair value gap formé après l'ouverture de New York.",
    "Le prix y revient souvent dans la journée et son sens donne le ton de l'ouverture.", T_NY + T_FVG + """Le gap retenu est le premier du jour de New York dont la bougie du milieu (i-1) est du
    même jour que i et a une heure >= start (9.5 = 9:30). top et bottom sont
    ses bords et side son sens (1 ou -1), de la barre i jusqu'à la fin du jour. Avant lui, top et bottom sont absents et side vaut 0.""",
    "first presented fvg, premier fvg, opening fvg, 9:30 fvg, first fvg", ("signed", 2), True, ("side",))


def deviations(df, n=3):
    p, *_ = _swings(df, n)
    size = p[1] - p[0]
    return tuple(p[1] + k * size for k in (1, 2, 2.5, 4))


put("STDVPROJ", "Standard Deviation Projections", I, {"n": 3}, ("x1", "x2", "x25", "x4"), deviations, "Projette la taille de la dernière jambe, dite de manipulation, de l'autre côté de son départ.",
    "Les lignes 2 à 2,5 et 4 sont les objectifs les plus suivis par cette méthode.", T_ALT + "La jambe va de p1 à p0. x1 = p1 + 1*(p1 - "
    "p0), x2 = p1 + 2*(p1 - p0), x25 = p1 + 2.5*(p1 - p0), x4 = p1 + 4*(p1 - p0). Absent tant qu'il n'y a pas deux points.",
    "stdv, standard deviation, projections, écarts-types ict, -2 -2.5 -4, ict projections", None, True)


def inner_outer(df, small=3, n=15):
    return smc.bos_choch(df, small)[2], smc.bos_choch(df, n)[2]


put("INTEXT", "Internal and External Structure", I, {"small": 3, "n": 15}, ("internal", "external"), inner_outer, "Donne le sens de la petite structure et celui de la grande.",
    "Quand les deux ont le même signe, le petit mouvement va dans le sens du grand.", T_BRK + "internal est la tendance après la barre i "
    "avec small à la place de n, external la même avec n. Valeurs 1, -1, ou 0 avant la première cassure.",
    "structure interne, structure externe, internal structure, swing structure, ibos", ("signed", 1), bounds=(-1, 1))


@njit(cache=True)
def _strong(h, low, top, bot, s):
    m = len(h)
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    hi = lo = strong = weak = np.nan
    t = 0
    for i in range(m):
        if not np.isnan(top[i]):
            hi = top[i]
        if not np.isnan(bot[i]):
            lo = bot[i]
        if s[i] > 0:
            strong, weak, t = lo, h[i], 1
        elif s[i] < 0:
            strong, weak, t = hi, low[i], -1
        elif t:
            weak = max(weak, h[i]) if t > 0 else min(weak, low[i])
        a[i], b[i] = strong, weak
    return a, b


def strong_weak(df, n=5):
    return _strong(*col(df, "high", "low"), *pivots(df, n), _break_side(df, n))


put("STRONGWEAK", "Strong and Weak High or Low", I, {"n": 5}, ("strong", "weak"), strong_weak, "Trace l'extrême à l'origine de la dernière cassure, dit fort, et l'extrême opposé, dit faible.",
    "Le niveau faible est la cible attendue et le niveau fort est celui dont la perte annule le mouvement.", T_BRK + """À une cassure haussière à la barre i, strong = dernier pivot bas confirmé
    (même s'il avait été oublié, absent s'il n'y en a pas eu) et
    weak = high[i]. À une cassure baissière, strong = dernier pivot haut confirmé et weak = low[i]. Aux barres sans cassure, strong ne change pas et weak devient le maximum de weak et high[i]
    après une cassure haussière, le minimum de weak et low[i] après
    une cassure baissière. Absents avant la première cassure.""", "strong high, weak high, strong low, weak low, protected low, niveau protégé, haut fort, bas faible", ("level", 0), True)


@njit(cache=True)
def _model(sw, brk, gap, wait):
    m = len(sw)
    out, s, born, broke = np.zeros(m), 0.0, 0, False
    for i in range(m):
        if sw[i] != 0:
            s, born, broke = sw[i], i, False
        if s != 0 and i - born > wait:
            s = 0.0
        if s != 0:
            broke = broke or brk[i] == s
            if broke and gap[i] == s and i > born:
                out[i], s = s, 0.0
    return out


def _gap_side(df):
    h, low = col(df, "high", "low")
    return _side(low > _back(h, 2), h < _back(low, 2))[0]


def model_2022(df, n=5, small=2, wait=20):
    return _model(smc.sweep(df, n)[0], _break_side(df, small), _gap_side(df), max(1, int(wait))),


sig("MODEL2022", "2022 Model (Sweep, Shift, Gap)", I, {"n": 5, "small": 2, "wait": 20}, model_2022, "Repère l'enchaînement d'une prise de "
    "liquidité, d'une cassure de structure, puis d'un fair value gap.",
    "Un 1 marque la séquence complète à la hausse, un -1 la séquence complète à la baisse.", T_BRK + """Ces cassures sont calculées avec small à la place de n. """ + T_FVG + """Prise de liquidité
    : avec les pivots de taille n, on garde le dernier pivot haut et le dernier
    pivot bas, mis à jour avant le test. Si low[i] < pivot bas, il est oublié, et il donne +1 si close[i] > pivot bas. Si high[i] > pivot haut, il est oublié, et il donne -1 si close[i] < pivot
    haut. La prise est la somme des deux. Suivi, à
    chaque barre : une prise non nulle à la barre b ouvre un suivi de ce sens s et remplace l'ancien. Il est abandonné si i - b > wait. Une cassure (BOS ou CHoCH) de sens s à la barre b ou après
    le valide. S'il est validé (à cette barre ou avant), que i > b et qu'un gap
    de sens s naît à la barre i, side = s et le suivi se termine.""", "ict 2022, modèle 2022, 2022 mentorship model, sweep mss fvg")


@njit(cache=True)
def _voids(h, low, g):
    m = len(h)
    side, a, b, edge = np.zeros(m), np.full(m, np.nan), np.full(m, np.nan), np.nan
    for i in range(2, m):
        if g[i] == 0:
            continue
        if g[i] != g[i - 1]:
            edge = h[i - 2] if g[i] > 0 else low[i - 2]
            continue
        top, bottom = (low[i], edge) if g[i] > 0 else (edge, h[i])
        if top > bottom:  # price came back before the end of the run: nothing is left empty
            side[i], a[i], b[i] = g[i], top, bottom
    return side, a, b


def void(df):
    h, low, c = col(df, "high", "low", "close")
    return tuple(_zones(c, *_voids(h, low, _gap_side(df))))


put("LIQVOID", "Liquidity Void", I, {}, ZONE, void, "Trace le vide laissé par un mouvement si rapide que plusieurs gaps de même sens se suivent.",
    "Le prix a tendance à revenir traverser ce vide, qui sert aussi d'appui dans le sens du mouvement.", T_FVG + """Un vide naît à la barre i quand les barres i-1 et i portent un gap de même sens,
    et s'étend tant que la série continue. Avec f la première barre de
    la série de gaps de même sens de suite : vide haussier de bord bas high[f-2] et de bord haut low[i], vide
baissier de bord haut low[f-2] et de bord bas high[i]. Rien si le bord haut n'est pas au-dessus du bord bas. """ +
T_HOLD,
    "liquidity void, vide de liquidité, void", None, True)


@njit(cache=True)
def _open_gaps(h, low, n):
    m = len(h)
    a, b, up, dn = np.zeros(m), np.zeros(m), np.zeros(m, np.bool_), np.zeros(m, np.bool_)
    for i in range(2, m):
        x = y = 0
        for j in range(max(2, i - n + 1), i):
            if up[j]:
                up[j] = low[i] > h[j - 2]
                x += up[j]
            elif dn[j]:
                dn[j] = h[i] < low[j - 2]
                y += dn[j]
        up[i], dn[i] = low[i] > h[i - 2], h[i] < low[i - 2]
        a[i], b[i] = x + up[i], y + dn[i]
    return a, b


put("OPENGAPS", "Count of Open Fair Value Gaps", I, {"n": 100}, ("bull", "bear"), lambda df, n=100: _open_gaps(*col(df, "high", "low"), max(1, int(n))),
    "Compte les fair value gaps récents que le prix n'a pas encore comblés, dans chaque sens.", "Beaucoup de gaps haussiers ouverts sous le prix signalent une hausse rapide laissée sans retour.",
    T_FVG + """Un gap haussier né à la barre j reste ouvert tant que tous les low
    des barres j+1 à i sont strictement au-dessus de high[j-2], un gap baissier tant que tous les high des barres j+1 à i sont strictement sous low[j-2]. bull et bear comptent les gaps ouverts nés
    aux barres i-n+1 à i. Valeur 0 aux barres 0 et 1.""",
    "nombre de fvg, gaps ouverts, open fvg count, unfilled gaps", ("pair", 0, 1), bounds=(0, None))


def line_sweep(df, n=5):
    top, bot = concepts.trendline(df, n)
    h, low, c = col(df, "high", "low", "close")
    return _side((low < bot) & (c > bot), (h > top) & (c < top))


sig("LINESWEEP", "Trendline Liquidity Sweep", I, {"n": 5}, line_sweep, "Repère une barre qui perce une ligne de tendance puis clôture de nouveau du bon côté.",
    "Un 1 marque la prise des stops sous une ligne montante, un -1 au-dessus d'une ligne descendante.", T_PIV + """Ligne d'appui : droite passant par les deux derniers pivots bas confirmés, placés
    à la barre de leur extrême, si le dernier est strictement plus haut que
    l'avant-dernier, prolongée jusqu'à la barre i. Ligne de résistance : la même avec les deux derniers pivots hauts, si le dernier est strictement plus bas. Pas de ligne sinon. side = 1 si low[i]
    < appui < close[i], -1 si
    high[i] > résistance > close[i], somme des deux si les deux sont vrais.""", "trendline liquidity, liquidité de ligne de tendance, sweep trendline, fausse cassure de ligne")


@njit(cache=True)
def _invert(h, low, c):
    m = len(c)
    out, top, bot = np.zeros(m), np.nan, np.nan  # top of the last bearish gap, bottom of the last bullish one
    for i in range(m):
        if c[i] < bot:
            out[i] -= 1
            bot = np.nan
        if c[i] > top:
            out[i] += 1
            top = np.nan
        if i > 1:
            if low[i] > h[i - 2]:
                bot = h[i - 2]
            if h[i] < low[i - 2]:
                top = low[i - 2]
    return out


sig("INVERSION", "Fair Value Gap Inversion Signal", I, {}, lambda df: (_invert(*col(df, "high", "low", "close")),), "Repère la clôture "
    "qui traverse en entier un fair value gap et en change le rôle.",
    "Un 1 marque un gap baissier franchi vers le haut, un -1 un gap haussier perdu.", T_FVG + """On garde le dernier gap de chaque sens. À chaque barre, avant d'enregistrer le gap né à cette barre
    : si close[i] < bord bas du gap haussier gardé, side reçoit -1 et ce gap est oublié. Si
    close[i] > bord haut du gap baissier gardé, side reçoit +1 et ce gap est oublié. side est la somme des deux.""", "ifvg, inversion fvg, gap inversé, inverse fair value gap")


def week_bias(df):
    b, k = _periods(period(df, "week"), df)
    h, low, c, h0, l0 = b["high"], b["low"], b["close"], b["high"].shift(), b["low"].shift()
    over, under = h > h0, low < l0
    v = np.select([c > h0, c < l0, over & ~under, under & ~over], [1.0, -1.0, -1.0, 1.0], 0.0)
    return _spread(S(v).where(h0.notna()).shift(), k),


put("WEEKBIAS", "Weekly Bias", I, {}, SIDE, week_bias, "Donne le sens attendu de la semaine d'après la façon dont la semaine passée a fini par rapport à la précédente.",
    "À 1 la semaine passée penche vers la hausse, à -1 vers la baisse, à 0 elle ne dit rien.", """Semaines du lundi 00:00 UTC au dimanche 24:00 UTC. A = dernière semaine terminée présente, Z =
    celle d'avant. Dans cet ordre : close(A) > high(Z) donne 1, close(A) < low(Z) donne
    -1, sinon high(A) > high(Z) sans low(A) < low(Z) donne -1, low(A) < low(Z) sans high(A) > high(Z) donne 1, sinon 0. La valeur vaut pour toute la semaine en cours et elle est absente tant que A
    et Z n'existent pas toutes les deux.""",
    "biais hebdomadaire, weekly bias, direction de la semaine", ("signed",), bounds=(-1, 1))


def supply_demand(df, n=20, mult=1.5):
    o, h, low, c = col(df, "open", "high", "low", "close")
    d = smc._displaced(df, max(2, int(n)), mult)
    calm = np.r_[False, ((np.abs(c - o) <= 0.5 * (h - low)) & (h > low))[:-1]]
    h1, l1 = _back(h), _back(low)
    return tuple(_zones(c, np.where(calm & np.where(d > 0, c > h1, c < l1), d, 0.0), h1, l1))


put("SUPPLYDEMAND", "Supply and Demand Zones", I, {"n": 20, "mult": 1.5}, ZONE, supply_demand, "Trace la petite bougie de pause d'où est parti un mouvement brusque.",
    "Un retour dans la zone de demande est surveillé pour l'achat, dans la zone d'offre pour la vente.", """La bougie i-1 est une pause si valeur absolue(close - open) <= 0.5 * (high - low) et
    high > low. La bougie i est brusque si valeur absolue(close - open) est strictement supérieure à
    mult * moyenne des corps des n barres i-n à i-1 et au moins 0.6 * (high - low). Pause suivie d'une bougie brusque haussière avec close[i] > high[i-1] : zone d'achat = high[i-1] et low[i-1].
    Pause suivie d'une bougie brusque baissière
    avec close[i] < low[i-1] : zone de vente = high[i-1] et low[i-1]. """ + T_HOLD, "offre et demande, supply demand, rally base rally, rbr, dbd, drop base rally, zone de demande, zone d'offre",
    None, True)


# ================================================================ statistics

def _log(df):
    return np.log(col(df, "close"))


def _ret(df):
    return np.r_[NAN, np.diff(_log(df))]


@njit(cache=True)
def _ar(x, n):
    """x[t] on x[t-1] over the last n values: coefficient, level it returns to and spread around it."""
    m = len(x)
    b, mu, sd = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    k = n - 1
    for i in range(n - 1, m):
        f = x[i - n + 1]
        mz = my = 0.0
        for j in range(i - n + 2, i + 1):
            mz += x[j - 1] - f
            my += x[j] - f
        mz /= k
        my /= k
        zz = zy = yy = 0.0
        for j in range(i - n + 2, i + 1):
            u, v = x[j - 1] - f - mz, x[j] - f - my
            zz += u * u
            zy += u * v
            yy += v * v
        if zz <= 1e-18:
            continue
        b[i] = zy / zz
        if 0 < b[i] < 1:
            mu[i] = f + (my - b[i] * mz) / (1 - b[i])
            sd[i] = np.sqrt(max(0.0, yy - b[i] * zy) / (k - 2) / (1 - b[i] ** 2))
    return b, mu, sd


T_AR = """x = ln(close). Sur les n dernières valeurs de x (n au moins 10), régression linéaire avec constante de x[t] sur x[t-1], donc n-1 couples : x[t] = a + b*x[t-1] + e. """


def half_life(df, n=100):
    n = max(10, int(n))
    b = _ar(_log(df), n)[0]
    ok = (b > 0) & (b < 1)
    return np.where(ok, np.minimum(-np.log(2) / np.log(np.where(ok, b, .5)), 10 * n), NAN),


put("HALFLIFE", "Half-Life of Mean Reversion", A, {"n": 100}, ("bars",), half_life, "Estime le nombre de barres nécessaires pour que la moitié d'un écart à la moyenne se résorbe.",
    "Une valeur courte signale un marché qui revient vite, une valeur longue un marché qui dérive.", T_AR + """bars = -ln(2)/ln(b), plafonné à 10*n. Absent si b <= 0, si b >= 1, ou si la somme des
    carrés des écarts de x[t-1] à sa moyenne est au plus 1e-18.""",
    "demi-vie, half life, retour à la moyenne, mean reversion speed", ("strength",), bounds=(0, None))


def ou_score(df, n=100):
    x = _log(df)
    _, mu, sd = _ar(x, max(10, int(n)))
    return _div(x - mu, np.where(sd > 1e-9, sd, 0)),


put("OUZ", "Ornstein-Uhlenbeck Score", A, {"n": 100}, ("score",), ou_score, "Mesure l'écart du prix à son niveau d'équilibre estimé, en écarts-types de ce modèle.",
    "Loin au-dessus de 0 le prix est tendu vers le haut, loin au-dessous vers le bas.", T_AR + """Équilibre mu = a/(1-b). Variance des erreurs s2 = somme des e*e / (n-3). Écart d'équilibre =
    racine(s2/(1-b*b)). score = (x[i] - mu)/écart d'équilibre. Absent si b <= 0, b >= 1, si
    l'écart est au plus 1e-9 ou si la somme des carrés des écarts de x[t-1] est au plus 1e-18.""", "ornstein uhlenbeck, s-score, ou process, retour à la moyenne, score ou", ("signed",))


@njit(cache=True)
def _adf(x, n):
    m = len(x)
    out = np.full(m, np.nan)
    k = n - 2
    for i in range(n - 1, m):
        first = i - n + 3
        a = b = d = 0.0
        f = x[i - n + 1]
        for t in range(first, i + 1):
            a += x[t - 1] - f
            b += x[t - 1] - x[t - 2]
            d += x[t] - x[t - 1]
        a, b, d = a / k, b / k, d / k
        aa = ab = bb = ad = bd = dd = 0.0
        for t in range(first, i + 1):
            u, v, w = x[t - 1] - f - a, x[t - 1] - x[t - 2] - b, x[t] - x[t - 1] - d
            aa += u * u
            ab += u * v
            bb += v * v
            ad += u * w
            bd += v * w
            dd += w * w
        det = aa * bb - ab * ab
        if aa <= 1e-18 or bb <= 1e-18 or det <= 1e-9 * aa * bb:
            continue
        p, q = (ad * bb - bd * ab) / det, (bd * aa - ad * ab) / det
        s2 = (dd - p * ad - q * bd) / (k - 3)
        if s2 > 1e-18:
            out[i] = p / np.sqrt(s2 * bb / det)
    return out


put("ADF", "Augmented Dickey-Fuller Statistic", A, {"n": 100}, ("stat",), lambda df, n=100: (_adf(_log(df), max(10, int(n))),), "Teste si "
    "le prix revient vers une moyenne au lieu de se promener au hasard.",
    "Sous -2,9 environ le retour à la moyenne est crédible, près de 0 le prix se comporte comme une marche au hasard.", """x = ln(close), d[t] = x[t] - x[t-1]. Sur les n dernières valeurs de x (n
    au moins 10), régression par moindres carrés avec constante de d[t] sur x[t-1] et
    d[t-1], un seul retard, donc n-2 lignes. stat = coefficient de x[t-1] divisé par son erreur type, variance des erreurs = somme des carrés / (n-2-3). Absent si la variance des erreurs, la somme
    des carrés centrés de x[t-1] ou celle de d[t-1] est au
    plus 1e-18, ou si le déterminant de la matrice 2x2 centrée est au plus 1e-9 fois le produit de sa diagonale.""", "adf, dickey fuller, stationnarité, racine unitaire, unit root, stationarity",
    None)


@njit(cache=True)
def _kpss(x, n):
    m = len(x)
    out, lag = np.full(m, np.nan), int(4 * (n / 100) ** 0.25)
    e = np.empty(n)
    for i in range(n - 1, m):
        f, s = x[i - n + 1], 0.0
        for j in range(n):
            e[j] = x[i - n + 1 + j] - f
            s += e[j]
        s /= n
        run = total = lrv = 0.0
        for j in range(n):
            e[j] -= s
            run += e[j]
            total += run * run
            lrv += e[j] * e[j]
        for q in range(1, lag + 1):
            g = 0.0
            for j in range(q, n):
                g += e[j] * e[j - q]
            lrv += 2 * (1 - q / (lag + 1)) * g
        if lrv > 1e-18:
            out[i] = total / (n * lrv)
    return out


put("KPSS", "KPSS Stationarity Statistic", A, {"n": 100}, ("stat",), lambda df, n=100: (_kpss(_log(df), max(10, int(n))),), "Teste si le "
    "prix reste autour d'un niveau fixe, en partant de l'idée que c'est le cas.",
    "Au-dessus de 0,46 environ le prix dérive, au-dessous il reste compatible avec un niveau stable.", """Sur les n dernières valeurs de x = ln(close) (n au moins 10) : e = x - moyenne, S[j] =
    somme des e jusqu'à j. L = partie entière de 4*(n/100)^0.25.
    V = somme des e[j]*e[j] + 2 * somme pour q de 1 à L de (1 - q/(L+1)) * somme des e[j]*e[j-q]. stat = somme des S[j]*S[j] / (n*V), ce qui revient à diviser par n*n la somme et par n la variance
    de long terme. Absent si V est au plus 1e-18.""",
    "kpss, stationnarité, stationarity test", ("strength",), bounds=(0, None))


@njit(cache=True)
def _dfa(r, n):
    m = len(r)
    out, y = np.full(m, np.nan), np.empty(n)
    k = 0
    while 4 * 2 ** k <= n // 4:
        k += 1
    lx = np.array([np.log(4.0 * 2 ** j) for j in range(k)])
    lx -= lx.mean()
    ly, den = np.empty(k), (lx * lx).sum()
    for i in range(n, m):
        s = 0.0
        for j in range(n):
            s += r[i - n + 1 + j]
        s /= n
        run = 0.0
        for j in range(n):
            run += r[i - n + 1 + j] - s
            y[j] = run
        ok = True
        for q in range(k):
            w = 4 * 2 ** q
            boxes = n // w
            su, total = w * (w * w - 1) / 12, 0.0
            for b in range(boxes):
                a = c = d = 0.0
                for j in range(w):
                    v = y[b * w + j]
                    a += v
                    c += v * (j - (w - 1) / 2)
                a /= w
                for j in range(w):
                    v = y[b * w + j] - a
                    d += v * v
                total += max(0.0, d - c * c / su)
            f = total / (boxes * w)
            if f <= 1e-24:
                ok = False
                break
            ly[q] = 0.5 * np.log(f)
        if ok:
            out[i] = (lx * ly).sum() / den
    return out


put("DFA", "Detrended Fluctuation Analysis", A, {"n": 128}, ("alpha",), lambda df, n=128: (_dfa(_ret(df), max(32, int(n))),), "Mesure la "
    "mémoire du marché en comparant ses fluctuations à plusieurs échelles.",
    "Près de 0,5 il n'y a pas de mémoire, au-dessus les mouvements se prolongent, au-dessous ils se corrigent.", T_RET + """Sur les n derniers rendements (n au moins 32, première valeur à la barre
    n) : profil y = somme cumulée de (r - moyenne). Échelles w = 4, 8, 16... tant que
    w <= partie entière de n/4. Pour chaque w, on découpe le profil depuis son début en partie entière de n/w boîtes de w points sans chevauchement (le reste est ignoré), on retire de chaque boîte
    sa droite des moindres carrés, et
    F(w) = racine de la moyenne des carrés des résidus de toutes les boîtes. alpha = pente des moindres carrés de ln F(w) sur ln w. Absent si un F(w) au carré est au plus 1e-24.""",
    "dfa, exposant alpha, mémoire longue, detrended fluctuation", ("strength",))


@njit(cache=True)
def _matches(r, n, tol, sample):
    """Approximate entropy, or sample entropy, with patterns of 2 bars."""
    m = len(r)
    out, x = np.full(m, np.nan), np.empty(n)
    c2, c3 = np.empty(n), np.empty(n)
    same = np.zeros(n + 2, np.uint8)
    for i in range(n, m):
        s = v = 0.0
        for j in range(n):
            x[j] = r[i - n + 1 + j]
            s += x[j]
        s /= n
        for j in range(n):
            v += (x[j] - s) ** 2
        if v <= 1e-18:
            continue
        near = tol * np.sqrt(v / n)
        a = b = 0
        c2[:], c3[:] = 1.0, 1.0
        for d in range(1, n - 1):  # all the pairs (j, j + d) at once
            for j in range(n - d):
                same[j] = abs(x[j] - x[j + d]) <= near
            if sample:
                for j in range(n - d - 2):
                    b += same[j] & same[j + 1]
                    a += same[j] & same[j + 1] & same[j + 2]
                continue
            for j in range(n - d - 1):
                two = same[j] & same[j + 1]
                c2[j] += two
                c2[j + d] += two
            for j in range(n - d - 2):
                three = same[j] & same[j + 1] & same[j + 2]
                c3[j] += three
                c3[j + d] += three
        if sample:
            if a > 0:
                out[i] = -np.log(a / b)
        else:
            p = q = 0.0
            for j in range(n - 1):
                p += np.log(c2[j] / (n - 1))
            for j in range(n - 2):
                q += np.log(c3[j] / (n - 2))
            out[i] = p / (n - 1) - q / (n - 2)
    return out


T_MATCH = T_RET + """Sur les n derniers rendements (n au moins 10, première valeur à la barre n), seuil = tol * écart-type de population (ddof 0). Deux motifs de k valeurs de suite se ressemblent
    si le plus grand écart absolu entre leurs valeurs de même
rang est inférieur ou égal au seuil. Absent si la somme des carrés des écarts à la moyenne est au plus 1e-18. """
put("APEN", "Approximate Entropy", A, {"n": 50, "tol": 0.2}, ("entropy",), lambda df, n=50, tol=0.2: (_matches(_ret(df), max(10, int(n)), float(tol), False),),
    "Mesure à quel point les petits motifs de rendements se répètent.",
    "Une valeur basse signale un marché régulier, une valeur haute un marché imprévisible.", T_MATCH + """Pour k = 2 puis 3, il y a N = n-k+1 motifs. Pour chacun, C = nombre de motifs qui lui
    ressemblent, lui-même compris, divisé par N. phi(k) = moyenne des ln(C).
    entropy = phi(2) - phi(3). Formule de Pincus.""", "entropie approchée, approximate entropy, apen, régularité", ("strength",))
put("SAMPEN", "Sample Entropy", A, {"n": 50, "tol": 0.5}, ("entropy",), lambda df, n=50, tol=0.5: (_matches(_ret(df), max(10, int(n)), float(tol), True),),
    "Mesure la chance que deux motifs semblables le restent une barre de plus.",
    "Une valeur basse signale des motifs qui se répètent, une valeur haute du désordre.", T_MATCH + """On prend les n-2 premiers départs possibles, sans comparer un motif à lui-même. B = nombre de
    paires de départs dont les motifs de 2 valeurs se ressemblent, A = nombre de
    paires dont les motifs de 3 valeurs se ressemblent. entropy = -ln(A/B). Absent si A = 0. Formule de Richman et Moorman.""", "entropie d'échantillon, sample entropy, sampen", ("strength",),
    bounds=(0, None))


@njit(cache=True)
def _permute(x, n):
    m = len(x)
    out, code = np.full(m, np.nan), np.full(m, -1, np.int64)
    for i in range(2, m):
        a, b, c = x[i - 2] > x[i - 1], x[i - 2] > x[i], x[i - 1] > x[i]
        code[i] = 4 * a + 2 * b + c
    hits = np.zeros(8)
    for i in range(2, m):
        hits[code[i]] += 1
        if i - n + 2 >= 2:
            hits[code[i - n + 2]] -= 1
        if i >= n - 1:
            e = 0.0
            for k in range(8):
                if hits[k] > 0:
                    p = hits[k] / (n - 2)
                    e -= p * np.log(p)
            out[i] = e / np.log(6)
    return out


put("PERMEN", "Permutation Entropy", A, {"n": 50}, ("entropy",), lambda df, n=50: (_permute(col(df, "close"), max(6, int(n))),), "Mesure le désordre des enchaînements de trois clôtures.",
    "À 1 tous les enchaînements sont aussi fréquents, plus bas certains dominent et le marché est plus lisible.", """Sur les n dernières clôtures (n au moins 6), prendre les n-2 triplets de
    clôtures de suite et classer chacun selon l'ordre de ses trois valeurs (6 ordres possibles, en cas d'égalité la plus
    ancienne compte comme la plus petite). p = fréquence de chaque ordre. entropy = -somme des p*ln(p) / ln(6), un ordre absent comptant pour 0.""",
    "entropie de permutation, permutation entropy, bandt pompe", ("strength",), bounds=(0, 1))


@njit(cache=True)
def _dims(x, n):
    """Katz, Sevcik and Petrosian fractal dimensions of the last n values."""
    m = len(x)
    katz, sev, pet = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    for i in range(n - 1, m):
        f = x[i - n + 1]
        path = far = 0.0
        hi = lo = f
        turns, last = 0, 0
        for j in range(i - n + 2, i + 1):
            d = x[j] - x[j - 1]
            path += abs(d)
            far = max(far, abs(x[j] - f))
            hi, lo = max(hi, x[j]), min(lo, x[j])
            s = 1 if d > 0 else -1 if d < 0 else 0
            if s != 0:
                turns += last == -s
                last = s
        if hi - lo <= 1e-12 * abs(f):
            continue
        steps = n - 1
        katz[i] = np.log(steps) / (np.log(steps) + np.log(far / path))
        long = 0.0
        for j in range(i - n + 2, i + 1):
            long += np.sqrt(1 / steps ** 2 + ((x[j] - x[j - 1]) / (hi - lo)) ** 2)
        sev[i] = 1 + np.log(long) / np.log(2 * steps)
        pet[i] = np.log(n) / (np.log(n) + np.log(n / (n + 0.4 * turns)))
    return katz, sev, pet


def _dim(k):
    return lambda df, n=50: (_dims(col(df, "close"), max(10, int(n)))[k],)


T_DIM = """Sur les n dernières clôtures (n au moins 10), x1 à xn. Absent si (max - min) est au plus 1e-12 * x1. """
put("KATZFD", "Katz Fractal Dimension", A, {"n": 50}, ("dimension",), _dim(0), "Mesure la rugosité du trajet du prix d'après sa longueur et son éloignement.",
    "Près de 1 le trajet est droit, plus haut il est haché.", T_DIM + "L = somme des valeurs absolues des variations, d = plus grande "
    "valeur absolue de (xj - x1), N = n-1. dimension = ln(N) / (ln(N) + ln(d/L)). Version sur les prix seuls, sans l'axe du temps.",
    "dimension fractale, katz, fractal dimension, rugosité", ("strength",))
put("SEVCIKFD", "Sevcik Fractal Dimension", A, {"n": 50}, ("dimension",), _dim(1), "Mesure la rugosité du prix après l'avoir ramené dans un carré de côté 1.",
    "Près de 1 le trajet est droit, près de 2 il remplit tout l'espace.", T_DIM + "Prix ramené : y = (x - min)/(max - min), temps ramené "
    ": pas de 1/(n-1). L = somme des racine((1/(n-1))^2 + (variation de y)^2). dimension = 1 + ln(L)/ln(2*(n-1)).",
    "dimension fractale, sevcik, fractal dimension, fdi", ("strength",))
put("PETROSIANFD", "Petrosian Fractal Dimension", A, {"n": 50}, ("dimension",), _dim(2), "Mesure la rugosité du prix par le nombre de ses changements de sens.",
    "Plus la valeur monte au-dessus de 1, plus le prix change souvent de sens.", T_DIM + """k = nombre de fois où deux variations non nulles de suite (les variations nulles sont sautées) sont de
    signes contraires. dimension = ln(n)/(ln(n) + ln(n/(n + 0.4*k))).""",
    "dimension fractale, petrosian, fractal dimension", ("strength",), bounds=(1, None))


@njit(cache=True)
def _higuchi(x, n, top):
    m = len(x)
    out = np.full(m, np.nan)
    lx = -np.log(np.arange(1, top + 1).astype(np.float64))
    lx -= lx.mean()
    den, ly = (lx * lx).sum(), np.empty(top)
    for i in range(n - 1, m):
        a, ok = i - n + 1, True
        for k in range(1, top + 1):
            total = 0.0
            for s in range(k):
                steps, part = (n - 1 - s) // k, 0.0
                for j in range(1, steps + 1):
                    part += abs(x[a + s + j * k] - x[a + s + (j - 1) * k])
                total += part * (n - 1) / (steps * k * k)
            total /= k
            if total <= 1e-12 * abs(x[a]):
                ok = False
                break
            ly[k - 1] = np.log(total)
        if ok:
            out[i] = (lx * ly).sum() / den
    return out


def higuchi(df, n=60, k=6):
    k = max(2, int(k))
    return _higuchi(col(df, "close"), max(3 * k, int(n)), k),


put("HIGUCHIFD", "Higuchi Fractal Dimension", A, {"n": 60, "k": 6}, ("dimension",), higuchi, "Mesure la rugosité du prix en comparant la longueur du trajet à plusieurs pas.",
    "Près de 1 le marché suit une direction, près de 1,5 il marche au hasard, plus haut il oscille.", """Sur les n dernières clôtures x1 à xN (k au moins 2, N = max(3k, n)). Pour chaque pas q de 1
    à k et chaque départ s de 1 à q : M = partie entière de (N-s)/q,
    L(s,q) = somme pour j de 1 à M de valeur absolue(x[s+j*q] - x[s+(j-1)*q]), multipliée par (N-1)/(M*q*q). L(q) = moyenne des L(s,q). dimension = pente des moindres carrés de ln L(q) sur
    ln(1/q). Absent si un L(q) est au plus 1e-12 * x1.""",
    "dimension fractale, higuchi, fractal dimension, hfd", ("strength",))


@njit(cache=True)
def _line_fit(c, n):
    """Straight line on the last n closes: slope t-statistic, R squared, distance of the last close in standard errors."""
    m = len(c)
    t, r2, z = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    uu = n * (n * n - 1) / 12
    for i in range(n - 1, m):
        f, s = c[i], 0.0
        for j in range(i - n + 1, i + 1):
            s += c[j] - f
        s /= n
        uy = yy = 0.0
        for j in range(n):
            y = c[i - n + 1 + j] - f - s
            uy += (j - (n - 1) / 2) * y
            yy += y * y
        if yy <= 1e-18 * f * f:
            continue
        r2[i] = min(1.0, uy * uy / uu / yy)
        left = (yy - uy * uy / uu) / (n - 2)
        if 1 - r2[i] > 1e-9:
            t[i] = uy / uu / np.sqrt(left / uu)
            z[i] = (-s - uy / uu * (n - 1) / 2) / np.sqrt(left)
    return t, r2, z


def _fit(k):
    return lambda df, n=50: (_line_fit(col(df, "close"), max(5, int(n)))[k],)


T_FIT = """Droite des moindres carrés sur les n dernières clôtures (n au moins 5), abscisses 0 à n-1. SST = somme des carrés des écarts des clôtures à leur moyenne, SSE = somme des carrés des
    résidus, R2 = 1 - SSE/SST. Absent si SST est au plus 1e-18 * close[i]^2. """
put("TRENDT", "t-Statistic of the Trend", A, {"n": 50}, ("t",), _fit(0), "Mesure la solidité de la pente du prix par rapport au bruit autour d'elle.",
    "Loin au-dessus de 0 la hausse est nette, loin au-dessous la baisse est nette, près de 0 il n'y a pas de tendance claire.",
    T_FIT + "t = pente / racine((SSE/(n-2)) / somme des carrés des abscisses centrées). Absent aussi si 1 - R2 est au plus 1e-9.",
    "t-stat, statistique t, tendance significative, trend scanning, slope t-stat", ("signed",))
put("REGZ", "Regression Residual Score", A, {"n": 50}, ("score",), _fit(2), "Mesure l'écart de la clôture à sa droite de régression, en erreurs types.",
    "Au-dessus de 2 le prix est très au-dessus de sa droite, sous -2 très au-dessous.", T_FIT + "score = (close[i] - valeur de la droite "
    "à la barre i) / racine(SSE/(n-2)). Absent aussi si 1 - R2 est au plus 1e-9.",
    "résidu de régression, regression z-score, écart à la régression, residual", ("signed",))


@njit(cache=True)
def _kendall(c, n):
    m = len(c)
    out, sd = np.full(m, np.nan), np.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    for i in range(n - 1, m):
        s = 0
        for a in range(i - n + 1, i):
            for b in range(a + 1, i + 1):
                s += (c[b] > c[a]) - (c[b] < c[a])
        out[i] = (s - (s > 0) + (s < 0)) / sd
    return out


put("MANNKENDALL", "Mann-Kendall Trend Test", A, {"n": 30}, ("z",), lambda df, n=30: (_kendall(col(df, "close"), max(4, int(n))),),
    "Teste la présence d'une tendance en comptant les paires de clôtures dans l'ordre croissant.",
    "Au-dessus de 2 la hausse est nette, sous -2 la baisse est nette.", """Sur les n dernières clôtures (n au moins 4) : S = somme sur toutes les paires (ancienne, récente) du signe de (récente -
    ancienne). z = (S-1)/s si S > 0, (S+1)/s si S < 0, 0 si S = 0, avec
    s = racine(n*(n-1)*(2n+5)/18). Pas de correction pour les égalités.""", "mann kendall, kendall, test de tendance, trend test", ("signed",))


@njit(cache=True)
def _theil(x, n):
    m = len(x)
    out, k = np.full(m, np.nan), n * (n - 1) // 2
    s = np.empty(k)
    for i in range(n - 1, m):
        q = 0
        for a in range(i - n + 1, i):
            for b in range(a + 1, i + 1):
                s[q] = (x[b] - x[a]) / (b - a)
                q += 1
        out[i] = 100 * np.median(s)
    return out


put("THEILSEN", "Theil-Sen Slope %", A, {"n": 14}, ("slope",), lambda df, n=14: (_theil(_log(df), max(3, int(n))),), "Mesure la pente du "
    "prix en % par barre, sans se laisser tromper par quelques barres folles.",
    "Au-dessus de 0 le prix monte, au-dessous il descend.", """x = ln(close). Sur les n dernières valeurs (n au moins 3), calculer (x[b] - x[a])/(b - a) pour toutes les paires a < b. slope = 100 *
    médiane de ces pentes (moyenne des deux valeurs centrales si leur nombre est pair).""",
    "theil sen, pente robuste, robust slope, régression robuste", ("signed",))


@njit(cache=True)
def _robust(c, n):
    m = len(c)
    out, w = np.full(m, np.nan), np.empty(n)
    for i in range(n - 1, m):
        w[:] = c[i - n + 1:i + 1]
        mid = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - mid))
        if mad > 1e-9 * abs(mid):
            out[i] = (c[i] - mid) / mad
    return out


put("ROBUSTZ", "Robust Z-Score (MAD)", A, {"n": 20}, ("score",), lambda df, n=20: (_robust(col(df, "close"), max(3, int(n))),), "Mesure "
    "l'écart de la clôture à sa médiane, sans que les valeurs extrêmes faussent l'échelle.",
    "Au-dessus de 3 le prix est anormalement haut, sous -3 anormalement bas.", """Sur les n dernières clôtures (n au moins 3) : med = médiane, MAD = médiane des valeurs absolues(close - med),
    médianes moyennées entre les deux valeurs centrales si n est pair. score = (close[i] - med)/(1.4826*MAD).
    Absent si 1.4826*MAD est au plus 1e-9 * med.""", "z-score robuste, mad, median absolute deviation, hampel, écart médian", ("signed",))


@njit(cache=True)
def _moments(r, n):
    """Mean and sums of the centred powers 2 to 4 of the last n returns, first value at bar n."""
    m = len(r)
    out = np.full((4, m), np.nan)
    for i in range(n, m):
        s = 0.0
        for j in range(i - n + 1, i + 1):
            s += r[j]
        s /= n
        a = b = d = 0.0
        for j in range(i - n + 1, i + 1):
            u = r[j] - s
            a += u * u
            b += u * u * u
            d += u * u * u * u
        if a > 1e-18:
            out[0, i], out[1, i], out[2, i], out[3, i] = s, a / n, b / n, d / n
    return out


T_VAR = """Absent avant la barre n et si la somme des carrés des écarts à la moyenne est au plus 1e-18. """


def return_z(df, n=50):
    n, r = max(3, int(n)), _ret(df)
    s, v, _, _ = _moments(r, n)
    return (r - s) / np.sqrt(v * n / (n - 1)),


put("RETURNZ", "Z-Score of the Last Return", A, {"n": 50}, ("score",), return_z, "Mesure si le dernier mouvement est grand par rapport aux mouvements récents.",
    "Au-dessus de 2 la hausse de la barre est inhabituelle, sous -2 la baisse l'est.", T_RET + "score = (r[i] - moyenne) / écart-type "
    "(ddof 1) des n derniers rendements, barre i comprise, n au moins 3. " + T_VAR, "z-score des rendements, return zscore, mouvement anormal", ("signed",))


def jarque_bera(df, n=100):
    n = max(4, int(n))
    _, v, c, d = _moments(_ret(df), n)
    return n / 6 * (c * c / v ** 3 + (d / v ** 2 - 3) ** 2 / 4),


put("JARQUEBERA", "Jarque-Bera Normality Test", A, {"n": 100}, ("stat",), jarque_bera, "Teste si les rendements récents ont la forme d'une courbe en cloche.",
    "Au-dessus de 6 environ les rendements ne sont pas normaux et les mouvements extrêmes sont plus fréquents.", T_RET + """Sur les n derniers rendements (n au moins 4), m2, m3, m4 = moyennes des
    puissances 2, 3 et 4 des écarts à la moyenne (division par n). S = m3/m2^1.5, K = m4/m2^2.
    stat = n/6 * (S^2 + (K-3)^2/4). """ + T_VAR, "jarque bera, normalité, normality test, queues épaisses", ("strength",), bounds=(0, None))


@njit(cache=True)
def _cusum(r, h):
    m = len(r)
    out, a, b = np.zeros(m), 0.0, 0.0
    for i in range(m):
        if np.isnan(h[i]) or h[i] <= 0:
            continue
        a, b = max(0.0, a + r[i]), min(0.0, b + r[i])
        if a > h[i]:
            out[i], a = 1, 0.0
        elif b < -h[i]:
            out[i], b = -1, 0.0
    return out


def cusum_filter(df, n=50, mult=2.0):
    n, r = max(3, int(n)), _ret(df)
    return _cusum(r, mult * np.sqrt(_moments(r, n)[1] * n / (n - 1))),


sig("CUSUMFILTER", "CUSUM Filter Signal", A, {"n": 50, "mult": 2.0}, cusum_filter, "Additionne les rendements et donne un signal dès que le cumul dépasse un seuil lié à la volatilité.",
    "Un 1 marque une hausse cumulée anormale, un -1 une baisse cumulée anormale.", T_RET + """seuil h[i] = mult * écart-type (ddof 1) des n derniers rendements, barre i comprise, n au moins 3,
    absent avant la barre n et si la somme des carrés des écarts à la moyenne est au plus 1e-18. a = b = 0 au
    départ. Aux barres où h existe et est positif : a = max(0, a + r), b = min(0, b + r). Si a > h, side = 1 et a = 0. Sinon, si b < -h, side = -1 et b = 0. Aux autres barres a et b ne changent
    pas.""",
    "cusum, filtre cusum, lopez de prado, cumulative sum, symmetric cusum filter")


@njit(cache=True)
def _break_test(r, n):
    m = len(r)
    out = np.full(m, np.nan)
    for i in range(n, m):
        s = v = run = top = 0.0
        for j in range(i - n + 1, i + 1):
            s += r[j]
        s /= n
        for j in range(i - n + 1, i + 1):
            run += r[j] - s
            v += (r[j] - s) ** 2
            top = max(top, abs(run))
        if v > 1e-18:
            out[i] = top / np.sqrt(v)
    return out


put("CUSUMBREAK", "CUSUM Break Test", A, {"n": 100}, ("stat",), lambda df, n=100: (_break_test(_ret(df), max(5, int(n))),), "Teste si le rendement moyen a changé au cours des dernières barres.",
    "Au-dessus de 1,36 un changement de régime est probable.", T_RET + """Sur les n derniers rendements (n au moins 5) : e = r - moyenne, S[k] = somme des k premiers e. stat = plus grande valeur
    absolue de S[k] / racine(somme des e*e), ce qui revient à diviser par écart-type * racine(n). """ + T_VAR,
    "cusum test, rupture, changement de régime, structural break, change point", ("strength",), bounds=(0, None))


@njit(cache=True)
def _ljung(r, n, lags):
    m = len(r)
    out = np.full(m, np.nan)
    for i in range(n, m):
        a, s, v = i - n + 1, 0.0, 0.0
        for j in range(a, i + 1):
            s += r[j]
        s /= n
        for j in range(a, i + 1):
            v += (r[j] - s) ** 2
        if v <= 1e-18:
            continue
        q = 0.0
        for k in range(1, lags + 1):
            g = 0.0
            for j in range(a + k, i + 1):
                g += (r[j] - s) * (r[j - k] - s)
            q += (g / v) ** 2 / (n - k)
        out[i] = n * (n + 2) * q
    return out


def ljung_box(df, n=100, lags=5):
    k = max(1, int(lags))
    return _ljung(_ret(df), max(k + 5, int(n)), k),


put("LJUNGBOX", "Ljung-Box Test", A, {"n": 100, "lags": 5}, ("stat",), ljung_box, "Teste si les rendements passés aident à prévoir les suivants.",
    "Au-dessus de 11 environ avec cinq retards, les rendements ne sont pas indépendants.", T_RET + """Sur les N derniers rendements, N = max(lags+5, n) : rho(k) = somme de (r[t]-m)(r[t-k]-m) à
    l'intérieur de la fenêtre / somme des (r-m)^2, m = moyenne de la fenêtre. stat = N*(N+2) * somme pour k de 1 à lags de
    rho(k)^2/(N-k). Absent avant la barre N et si la somme des (r-m)^2 est au plus 1e-18.""", "ljung box, autocorrélation, bruit blanc, white noise test, portmanteau", ("strength",), bounds=(0,
    None))


@njit(cache=True)
def _runs(r, n):
    m = len(r)
    out = np.full(m, np.nan)
    for i in range(n, m):
        a = b = k = 0
        last = 0
        for j in range(i - n + 1, i + 1):
            s = 1 if r[j] > 0 else -1 if r[j] < 0 else 0
            if s == 0:
                continue
            a += s > 0
            b += s < 0
            k += s != last
            last = s
        t = a + b
        if a == 0 or b == 0:
            continue
        x = 2.0 * a * b
        v = x * (x - t) / (t * t * (t - 1.0))
        if v > 0:
            out[i] = (k - x / t - 1) / np.sqrt(v)
    return out


put("RUNSTEST", "Runs Test", A, {"n": 50}, ("z",), lambda df, n=50: (_runs(_ret(df), max(5, int(n))),), "Teste si les hausses et les baisses se suivent en paquets ou en alternance.",
    "Sous 0 les barres de même sens se regroupent, au-dessus de 0 elles alternent plus que par hasard.", T_RET + """Sur les n derniers rendements (n au moins 5), les rendements nuls sont retirés.
    a = nombre de hausses, b = nombre de baisses, t = a+b, k = nombre de séries de même signe.
    Moyenne attendue = 2ab/t + 1, variance = 2ab(2ab - t)/(t^2 (t-1)). z = (k - moyenne attendue)/racine(variance). Absent avant la barre n, si a = 0, si b = 0 ou si la variance est nulle.""",
    "test des séries, runs test, wald wolfowitz, séries", None)


@njit(cache=True)
def _arch(r, n):
    m = len(r)
    out = np.full(m, np.nan)
    k = n - 1
    for i in range(n, m):
        a, s = i - n + 1, 0.0
        for j in range(a, i + 1):
            s += r[j]
        s /= n
        mx = my = 0.0
        for j in range(a + 1, i + 1):
            mx += (r[j - 1] - s) ** 2
            my += (r[j] - s) ** 2
        mx /= k
        my /= k
        xx = xy = yy = 0.0
        for j in range(a + 1, i + 1):
            u, v = (r[j - 1] - s) ** 2 - mx, (r[j] - s) ** 2 - my
            xx += u * u
            xy += u * v
            yy += v * v
        if mx > 1e-18 and my > 1e-18 and xx > 1e-9 * mx * mx and yy > 1e-9 * my * my:
            out[i] = k * xy * xy / (xx * yy)
    return out


put("ARCHLM", "ARCH Effect Test", A, {"n": 100}, ("stat",), lambda df, n=100: (_arch(_ret(df), max(10, int(n))),), "Teste si les grosses barres se suivent, donc si la volatilité arrive par vagues.",
    "Au-dessus de 3,8 environ la volatilité d'une barre aide à prévoir celle de la suivante.", T_RET + """Sur les n derniers rendements (n au moins 10) : e = (r - moyenne)^2. Sur les n-1 couples
    (e[t-1], e[t]), R2 = carré de leur corrélation linéaire. stat = (n-1)*R2. Absent avant la barre n, si la moyenne de e[t-1] ou de e[t] est
    au plus 1e-18, ou si l'une des deux sommes des carrés centrés est au plus 1e-9 fois le carré de cette moyenne. Test d'Engle à un retard.""",
    "arch lm, engle, vagues de volatilité, volatility clustering, garch test", ("strength",), bounds=(0, None))


@njit(cache=True)
def _slide(w, old, new):
    """Replaces a value of a sorted array and keeps it sorted."""
    k = min(np.searchsorted(w, old), len(w) - 1)
    while k + 1 < len(w) and w[k + 1] < new:
        w[k] = w[k + 1]
        k += 1
    while k > 0 and w[k - 1] > new:
        w[k] = w[k - 1]
        k -= 1
    w[k] = new


@njit(cache=True)
def _hill(r, n):
    m = len(r)
    out = np.full(m, np.nan)
    if m <= n:
        return out
    k, a = max(3, n // 10), np.sort(np.abs(r[1:n + 1]))
    for i in range(n, m):
        if i > n:
            _slide(a, abs(r[i - n]), abs(r[i]))
        base, s = a[n - 1 - k], 0.0
        if base > 0:
            for j in range(k):
                s += np.log(a[n - 1 - j] / base)
            if s > 1e-9:
                out[i] = k / s
    return out


put("HILLTAIL", "Hill Tail Index", A, {"n": 100}, ("alpha",), lambda df, n=100: (_hill(_ret(df), max(20, int(n))),), "Estime l'épaisseur des queues, donc la fréquence des mouvements extrêmes.",
    "Une valeur basse, vers 2 ou 3, signale des mouvements extrêmes fréquents, une valeur haute un marché plus sage.", T_RET + """Sur les valeurs absolues des n derniers rendements (n au moins 20,
    première valeur à la barre n), triées de la plus grande X1 à la plus petite. k = max(3, partie entière de n/10).
    alpha = k / somme pour j de 1 à k de ln(Xj/X(k+1)). Absent si X(k+1) = 0 ou si la somme est au plus 1e-9.""", "hill, indice de queue, tail index, queues épaisses, fat tails", ("strength",),
    bounds=(0, None))


@njit(cache=True)
def _streak_odds(c, least, cap):
    m = len(c)
    out, up, seen = np.full(m, np.nan), np.zeros(2 * cap + 1), np.zeros(2 * cap + 1)
    s = 0
    for i in range(1, m):
        if i > 1:
            seen[s + cap] += 1
            up[s + cap] += c[i] > c[i - 1]
        if c[i] > c[i - 1]:
            s = min(cap, max(s, 0) + 1)
        elif c[i] < c[i - 1]:
            s = max(-cap, min(s, 0) - 1)
        else:
            s = 0
        if seen[s + cap] >= least:
            out[i] = 100 * up[s + cap] / seen[s + cap]
    return out


put("STREAKPROB", "Chance of an Up Bar after this Streak %", A, {"least": 20}, ("probability",), lambda df, least=20: (_streak_odds(col(df, "close"), max(1, int(least)), 5),),
    "Donne la part de barres de hausse qui ont suivi, dans le passé, une série comme celle en cours.", "Au-dessus de 50 le passé penche "
    "vers une hausse à la barre suivante, au-dessous vers une baisse.", """Série s à la barre i, à partir de la barre 1 : nombre signé de
    clôtures de suite en hausse (positif) ou en baisse (négatif), 0 si close[i] = close[i-1], borné entre -5 et 5. Pour chaque valeur de s, on compte depuis le début des données les barres j de 1
    à i-1 où la série valait s, et parmi elles celles où
    close[j+1] > close[j]. probability = 100 * ce second compte / le premier, pour la série de la barre i. Absent si le premier compte est inférieur à least.""",
    "probabilité de série, streak, suite de bougies, chances de hausse, win rate", ("value", 50), bounds=(0, 100))


@njit(cache=True)
def _next_move(r, least):
    m = len(r)
    out, s, k = np.full(m, np.nan), np.zeros(3), np.zeros(3)
    q = -1
    for i in range(1, m):
        if q >= 0:
            s[q] += r[i]
            k[q] += 1
        q = 2 if r[i] > 0 else 0 if r[i] < 0 else 1
        if k[q] >= least:
            out[i] = 100 * s[q] / k[q]
    return out


put("NEXTDRIFT", "Average Next Move after such a Bar %", A, {"least": 30}, ("drift",), lambda df, least=30: (_next_move(_ret(df), max(1, int(least))),),
    "Donne le mouvement moyen qui a suivi, dans le passé, une barre de même couleur que la dernière.",
    "Au-dessus de 0 le passé penche vers une hausse à la barre suivante, au-dessous vers une baisse.", T_RET + """Couleur d'une barre = signe de r (hausse, baisse ou nul). Pour la couleur de la
    barre i, prendre toutes les barres j de 1 à i-1 de même couleur. drift = 100 * moyenne des
    r[j+1]. Absent s'il y en a moins de least.""", "dérive, next bar, barre suivante, biais statistique, momentum ou retour", ("signed",))


@njit(cache=True)
def _wavelet(x, n):
    m = len(x)
    out, d = np.full(m, np.nan), np.full((4, m), np.nan)
    a = x.copy()
    for q in range(4):
        w = 2 ** q
        b = np.full(m, np.nan)
        for i in range(w, m):
            b[i] = (a[i] + a[i - w]) / 2
        d[q] = a - b
        a = b
    for i in range(n + 14, m):
        s = np.zeros(4)
        for q in range(4):
            for j in range(i - n + 1, i + 1):
                s[q] += d[q, j] ** 2
        if s.sum() > 1e-18:
            out[i] = 100 * (s[0] + s[1]) / s.sum()
    return out


put("WAVELETNOISE", "Haar Wavelet Noise Share %", A, {"n": 64}, ("share",), lambda df, n=64: (_wavelet(_log(df), max(4, int(n))),),
    "Mesure la part des petites vagues dans l'agitation totale du prix, à l'aide d'ondelettes.",
    "Une valeur haute signale un marché bruité, une valeur basse un marché porté par des vagues plus longues.", """A0 = ln(close). Pour q de 1 à 4 : Aq[i] = (Aq-1[i] + Aq-1[i - 2^(q-1)])/2 et
    détail Dq = Aq-1 - Aq (ondelette de Haar à trous, sur le passé seulement).
    Eq = somme des carrés de Dq sur les n dernières barres (n au moins 4). share = 100 * (E1 + E2)/(E1 + E2 + E3 + E4). Première valeur à la barre n+14. Absent si la somme est au plus 1e-18.""",
    "ondelettes, haar, wavelet, bruit, décomposition", ("strength",), bounds=(0, 100))


@njit(cache=True)
def _mode(c, n, bins):
    m = len(c)
    out, hits = np.full(m, np.nan), np.zeros(bins)
    for i in range(n - 1, m):
        lo = hi = c[i]
        for j in range(i - n + 1, i):
            lo, hi = min(lo, c[j]), max(hi, c[j])
        if hi - lo <= 1e-12 * hi:
            out[i] = c[i]
            continue
        hits[:] = 0
        for j in range(i - n + 1, i + 1):
            hits[min(bins - 1, int((c[j] - lo) / (hi - lo) * bins))] += 1
        out[i] = lo + (np.argmax(hits) + 0.5) * (hi - lo) / bins
    return out


put("PRICEMODE", "Most Visited Price", L, {"n": 100, "bins": 20}, ("mode",), lambda df, n=100, bins=20: (_mode(col(df, "close"), max(2, int(n)), max(2, int(bins))),),
    "Trace le prix où le marché a clôturé le plus souvent ces dernières barres.",
    "Au-dessus de la ligne le prix a quitté sa zone habituelle par le haut, au-dessous par le bas.", """Sur les n dernières clôtures (n au moins 2) : lo et hi = minimum et maximum. bins cases
    égales (au moins 2), case d'une clôture = min(bins-1, partie entière de ((close-lo)/(hi-lo)*bins)). mode = milieu de la case la
    plus remplie, la plus basse en cas d'égalité = lo + (case + 0.5)*(hi-lo)/bins. Si hi - lo est au plus 1e-12*hi, mode = close[i].""",
    "mode, prix le plus fréquent, prix visité, histogramme des prix, tpo", ("level", 0), True)


def density(df, n=20):
    h, low, c = col(df, "high", "low", "close")
    n = max(2, int(n))
    size = (S(h).rolling(n).max() - S(low).rolling(n).min()).to_numpy()
    return _div(_mean(h - low, n) * n, np.where(size > 1e-12 * c, size, 0)),


put("PRICEDENSITY", "Price Density", A, {"n": 20}, ("density",), density, "Compare la somme des amplitudes des barres à l'amplitude totale de la période.",
    "Une valeur haute signale des barres qui se chevauchent dans une plage étroite, une valeur basse un mouvement dégagé.", """density = somme de (high - low) sur les n dernières barres (n au
    moins 2) / (plus haut high - plus bas low de ces barres). Absent si le dénominateur est au plus 1e-12 * close.""",
    "densité des prix, price density, kaufman, bruit, noise", ("strength",), bounds=(0, None))
