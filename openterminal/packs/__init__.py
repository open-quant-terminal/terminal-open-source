"""More indicators, in families. Each entry carries its formula in words, so that a second version can be written from the text alone.

`<family>.py` holds LIST, the version used by the terminal. `<family>_ref.py` holds REF, written from the text only by someone who has not
read the first one. The tests compare both, and check that no value depends on a later bar.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

FAMILIES = ("vwap_orb", "averages", "oscillators", "volatility_trend", "patterns_stats")


@dataclass(frozen=True)
class Entry:
    name: str
    label: str                       # English
    group: str
    params: dict
    outputs: tuple[str, ...]
    overlay: bool                    # drawn on the price
    compute: Callable                # (df, **params) -> tuple of float64 arrays, one per output
    what: str                        # French, one sentence: what it measures
    read: str                        # French, one sentence: how to read it
    formula: str                     # French, complete: enough to write it again without the code
    words: str = ""                  # other names people type to find it
    stance: tuple | None = None      # how it gives a direction, see stance.py
    off_price: tuple[str, ...] = ()  # outputs of an overlay that are not prices
    bounds: tuple | None = None


def entries() -> list[Entry]:
    return [e for f in FAMILIES for e in import_module(f".{f}", __name__).LIST]


def references() -> dict[str, Callable]:
    return {k: v for f in FAMILIES for k, v in import_module(f".{f}_ref", __name__).REF.items()}
