"""The hours of the ICT windows and of the sessions, checked against a clock written by hand, winter and summer."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from openterminal import sheets
from openterminal.indicators import Cache

NY, UTC = ZoneInfo("America/New_York"), ZoneInfo("UTC")
# UTC offset of New York that week: 5 h in winter, 4 h in summer, and the two weeks where the clock changes.
WEEKS = {"winter": "2025-01-13", "summer": "2025-07-14", "spring change": "2025-03-07", "autumn change": "2025-10-31"}


def bars(start, minutes, days=5):
    t = pd.date_range(start, periods=days * 1440 // minutes, freq=f"{minutes}min", tz="UTC")
    p = 100 + np.sin(np.arange(len(t)) / 9)
    return pd.DataFrame({"timestamp": t, "open": p, "high": p + 1, "low": p - 1, "close": p + .1, "volume": 1.0})


def killzone(m):
    return 1 if m >= 1200 else 2 if 120 <= m < 300 else 3 if 420 <= m < 600 else 4 if 600 <= m < 720 else 0


def silver(m):
    return {3: 1, 10: 2, 14: 3}.get(m // 60, 0)


def session(m):
    return 1 if m >= 1080 or m < 120 else 2 if m < 480 else 3 if m < 1020 else 0


def macro(m):
    return int(any(a <= m < b for a, b in ((153, 180), (243, 270), (530, 550), (590, 610), (650, 670), (710, 730), (790, 820), (915, 945))))


HAND = {"KILLZONE": killzone, "SILVERBULLET": silver, "SESSIONID": session, "LUNCHHOUR": lambda m: int(720 <= m < 780),
        "FIRSTHOUR": lambda m: int(570 <= m < 630), "POWERHOUR": lambda m: int(900 <= m < 960)}


@pytest.mark.parametrize("week", WEEKS)
@pytest.mark.parametrize("name", HAND)
def test_windows_follow_the_clock_of_new_york(name, week):
    df = bars(WEEKS[week], 5)
    got = Cache(df).get(name)[0]
    for t, v in zip(df["timestamp"], got, strict=True):
        there = t.to_pydatetime().astimezone(NY)
        assert v == HAND[name](there.hour * 60 + there.minute), (name, t, there)


@pytest.mark.parametrize("utc,hour,zone", [("2025-01-15 08:00", 3, 1), ("2025-07-15 07:00", 3, 1), ("2025-01-15 15:00", 10, 2),
                                           ("2025-07-15 14:00", 10, 2), ("2025-01-15 19:00", 14, 3), ("2025-07-15 18:00", 14, 3)])
def test_silver_bullet_on_known_dates(utc, hour, zone):
    at = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    assert at.astimezone(NY).hour == hour
    df = bars((at - timedelta(days=2)).date().isoformat(), 5, 4)
    v = Cache(df).get("SILVERBULLET")[0]
    i = int(np.flatnonzero(df["timestamp"] == pd.Timestamp(at))[0])
    assert v[i - 1] == 0 and (v[i:i + 12] == zone).all() and v[i + 12] == 0


def test_judas_needs_a_false_start():
    """Asian range 99-101. The price runs above it at 3:00 in New York, closes back inside at 4:00: a sell, once, on that bar."""
    df = bars("2025-01-14", 60, 2)
    there = [t.to_pydatetime().astimezone(NY) for t in df["timestamp"]]
    for c, v in (("open", 100.0), ("high", 101.0), ("low", 99.0), ("close", 100.0)):
        df[c] = v
    at = {(t.day, t.hour): i for i, t in enumerate(there)}
    df.loc[at[15, 3], ["high", "close"]] = 103.0, 102.0
    df.loc[at[15, 4], "open"] = 102.0
    df.loc[at[15, 4], "high"] = 102.5
    side = np.nan_to_num(Cache(df).get("JUDAS")[-1])
    assert np.flatnonzero(side).tolist() == [at[15, 4]] and side[at[15, 4]] == -1


def test_the_sheet_marks_the_price():
    df = bars("2025-01-06", 60, 40)
    for name in ("KILLZONE", "SILVERBULLET", "JUDAS", "BOSCHOCH", "MSS"):
        s = sheets.sheet(name, Cache(df))
        assert all(o["pane"] == "price" for o in s["display"][name]["outputs"].values()), name
    long = sheets.sheet("SILVERBULLET", Cache(bars("2025-01-06", 240, 100)))
    assert long["checks"][0]["state"] == "none" and "heure" in long["checks"][0]["detail"]
