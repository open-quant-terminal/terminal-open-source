"""The optional Rust core (folder `native/`). Each function answers None when the library is absent, or when it leaves the case to Python: the caller then goes on with its own code,
which gives the same result. OPENTERMINAL_NATIVE=0 turns it off."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

try:
    import openterminal_native as core
except ImportError:
    core = None
if os.environ.get("OPENTERMINAL_NATIVE") == "0" or getattr(core, "VERSION", "") != "0.1.0":  # a library built for another version is not used
    core = None
FIELDS = ("open", "high", "low", "close", "volume")


def _columns(df: pd.DataFrame) -> tuple | None:
    if str(df["timestamp"].dtype) != "datetime64[ns, UTC]" or any(df[c].dtype != np.float64 for c in FIELDS):
        return None
    return (np.ascontiguousarray(df["timestamp"].to_numpy("datetime64[ns]").view("int64")), *(np.ascontiguousarray(df[c].to_numpy()) for c in FIELDS))


def _arrays(columns) -> list[np.ndarray]:
    return [np.frombuffer(c, "int64" if i == 0 else "float64") for i, c in enumerate(columns)]


def _frame(columns) -> pd.DataFrame:
    t, *x = _arrays(columns)
    return pd.DataFrame({"timestamp": pd.DatetimeIndex(t.view("datetime64[ns]")).tz_localize("UTC"), **dict(zip(FIELDS, x, strict=True))}, copy=False)


def read_csv(raw: bytes) -> pd.DataFrame | None:
    got = core.read_csv(raw) if core else None
    return None if got is None else _frame(got)


def normalize(df: pd.DataFrame) -> pd.DataFrame | None:
    columns = _columns(df) if core else None
    got = None if columns is None else core.normalize(columns)
    return None if got is None else _frame(got)


def quality(df: pd.DataFrame) -> tuple | None:
    columns = _columns(df) if core and len(df) else None
    return None if columns is None else core.quality(columns)


def chart(df: pd.DataFrame) -> bytes | None:
    """The six columns written in JSON, without the braces around them."""
    columns = _columns(df) if core else None
    return None if columns is None else core.json(columns)


def _files(columns, sizes: list[int]) -> list[pd.DataFrame | None]:
    """One table per file, times as plain numbers. None: this file is left to Python."""
    t, *x = _arrays(columns)
    out, at = [], 0
    for n in sizes:
        out.append(None if n < 0 else pd.DataFrame({"timestamp": t[at:at + n], **{k: v[at:at + n] for k, v in zip(FIELDS, x, strict=True)}}, copy=False))
        at += max(n, 0)
    return out


def bi5(files: list[bytes], starts: list[int], point: float) -> list[pd.DataFrame | None]:
    return _files(*core.read_bi5(files, starts, point)) if core and files else [None] * len(files)


def zips(files: list[bytes]) -> list[pd.DataFrame | None]:
    return _files(*core.read_zips(files)) if core and files else [None] * len(files)
