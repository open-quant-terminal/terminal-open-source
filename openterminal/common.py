"""User keys and the rule that hides unfinished bars. Shared by every price source."""
from __future__ import annotations

import json
import os
from contextvars import ContextVar
from datetime import UTC, datetime

import pandas as pd

from .data import TIMEFRAMES, home

# ---------------------------------------------------------------- user keys

def _keys_file():
    return home() / "keys.json"


def _saved() -> dict:
    """The keys on disk. A damaged file counts as no key: the terminal must still open."""
    try:
        kept = json.loads(_keys_file().read_text())
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def get_key(name: str) -> str:
    value = os.environ.get(name) or _saved().get(name)
    if not value:
        raise PermissionError(f"{name} is not set: add your own key in Connections")
    return value


def has_key(name: str) -> bool:
    try:
        return bool(get_key(name))
    except PermissionError:
        return False



def futures_ready() -> bool:
    """True once a futures source is connected, with its keys, or has already sent prices."""
    from . import data
    from .connectors import CONNECTORS
    group = [c for c in CONNECTORS.values() if c.group == "futures"]
    return any(c.keys and all(map(has_key, c.keys)) for c in group) or any(n.startswith(tuple(f"{c.id}_" for c in group)) for n in data.names())


tell: ContextVar = ContextVar("tell", default=None)  # a long download says how far it is: tell(share)
forming: ContextVar[bool] = ContextVar("forming", default=False)  # only the live chart sets it: a backtest never sees an unfinished bar


def closed_only(df: pd.DataFrame, tf: str, now: datetime | None = None) -> pd.DataFrame:
    """Drops the bar still forming: its close is not known yet."""
    if forming.get():
        return df
    now = pd.Timestamp(now or datetime.now(UTC))
    return df[df["timestamp"] + pd.Timedelta(seconds=TIMEFRAMES[tf]) <= now].reset_index(drop=True)
