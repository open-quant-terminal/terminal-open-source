"""What a position pays to stay open: a rate for a buyer and another one for a seller, night by night.

The broker's own margin (`financing`) is paid by both sides. On top of it comes the market rate, which depends on what is traded:
- "fx:EUR:USD": a buyer of EUR/USD lends euros and borrows dollars. They pay the dollar rate and receive the euro rate, a seller the opposite;
- "metal:USD" and "cfd:USD": a buyer borrows the money to hold the asset and pays the rate of that currency, a seller receives it;
- "cfd": the margin only (oil, gas, bonds: their price already holds the interest);
- "perp": the usual funding of crypto contracts, 0.01% every 8 hours, paid by a buyer. What a seller often receives is left out;
- "borrow:5": a seller pays 5% a year to borrow what they sell, a buyer pays nothing;
- "hold:15": a buyer pays 15% a year more than a seller (crypto CFDs).
Nights are counted at 17:00 in New York for brokers, three on Wednesday for currencies and metals, three on Friday for other CFDs, none at the weekend.
Rates are those of central banks on the day itself (Bank for International Settlements): nothing is known in advance.
"""
from __future__ import annotations

import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


@lru_cache(1)
def table() -> dict:
    return json.loads(Path(__file__).with_name("rates.json").read_text(encoding="utf-8"))


def currencies(carry: str) -> list[str]:
    return carry.split(":")[1:] if carry.startswith(("fx:", "metal:", "cfd:")) else []


def known(currency: str) -> bool:
    return currency in table()["rates"]


def needed(carry: str) -> dict[str, list]:
    """The rates this market reads."""
    return {c: table()["rates"][c] for c in currencies(carry)}


def nightly(ts, financing: float, carry: str, rates: dict) -> np.ndarray:
    """Share of the position's value paid between each bar and the one before, by a buyer (first row) and a seller (second row). Negative: received."""
    kind, *names = carry.split(":")
    now = pd.DatetimeIndex(ts).tz_convert("UTC")
    seconds = now.tz_localize(None).values.astype("datetime64[s]").astype("int64")
    if kind == "perp":
        count = np.floor_divide(seconds, 28800)
        paid = np.diff(count, prepend=count[:1]) / 3 / 365 / 100
        return np.stack([paid * (financing + 10.95), paid * financing])  # 0.01% three times a day
    if kind in ("", "borrow", "hold"):  # each midnight UTC, weekends included
        day = np.floor_divide(seconds, 86400)
        paid = np.diff(day, prepend=day[:1]) / 365 / 100
        more = float(names[0]) if names else 0.0
        return np.stack([paid * (financing + more * (kind == "hold")), paid * (financing + more * (kind == "borrow"))])
    town = now.tz_convert("America/New_York").tz_localize(None).values.astype("datetime64[s]").astype("int64")
    day = np.floor_divide(town + 7 * 3600, 86400)  # a broker's day ends at 17:00 in New York
    days = np.arange(day.min(), day.max() + 1)
    # From Sunday to Saturday
    nights = np.array((0, 1, 1, 3, 1, 1, 0) if kind in ("fx", "metal") else (0, 1, 1, 1, 1, 3, 0), "float64")[(days + 4) % 7]

    def rate(currency):
        steps = rates[currency]
        when = np.array([s[0] for s in steps], "datetime64[D]").astype("int64")
        return np.array([s[1] for s in steps], "float64")[np.maximum(np.searchsorted(when, days, side="right") - 1, 0)]

    cost = rate(names[1]) - rate(names[0]) if kind == "fx" else rate(names[0]) if names else np.zeros(len(days))
    out = []
    for side in (cost, -cost):
        total = np.concatenate([[0.0], np.cumsum(nights * (financing + side) / 365 / 100)])[day - days[0]]
        out.append(np.diff(total, prepend=total[:1]))
    return np.stack(out)


_kept: dict[tuple, np.ndarray] = {}


def shares(ts: pd.Series, financing: float, carry: str) -> np.ndarray:
    """`nightly`, kept: a search asks for the same one thousands of times."""
    if not financing and not carry:
        return np.zeros((2, len(ts)))
    raw = ts.dt.as_unit("s").astype("int64").to_numpy()
    key = (len(raw), int(raw[0]), int(raw[-1]), zlib.crc32(raw), financing, carry)
    if key not in _kept:
        if len(_kept) > 40:
            _kept.clear()
        got = nightly(ts, financing, carry, needed(carry))
        got.flags.writeable = False
        _kept[key] = got
        return got
    return _kept[key]
