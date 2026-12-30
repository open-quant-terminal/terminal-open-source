"""What a concept looks like once drawn on the candles, the way a trader draws it by hand.

box     a zone, from its candle of origin to the bar that cancels it. b None: still valid at the last bar
path    straight lines through points (bar, price): a broken swing, a neckline, a harmonic pattern
Bars are positions in the frame. `known` is the bar where the rule had seen enough: before it, the drawing is hindsight, and the chart shows it lighter.
A figure never feeds a rule: strategies read the outputs of the indicator, which only use the past.
"""
from __future__ import annotations


def box(a, b, top, bottom, side=0, text="", known=None):
    return {"kind": "box", "a": int(a), "b": None if b is None else int(b), "top": float(top), "bottom": float(bottom), "side": int(side), "text": text,
            "known": int(a if known is None else known)}


def path(points, side=0, text="", known=None, dash=False, fill=False, names=()):
    """`names`: one short word per point (X, A, B...), written next to it. `text` is written in the middle of the first segment."""
    p = [[int(i), float(x)] for i, x in points]
    return {"kind": "path", "points": p, "side": int(side), "text": text, "known": int(p[-1][0] if known is None else known), "dash": bool(dash), "fill": bool(fill),
            "names": list(names)}
