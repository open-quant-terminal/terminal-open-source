"""OHLCV normalisation, quality report and local storage."""
from __future__ import annotations

import io
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import native

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
TIMEFRAMES = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}
ALIASES = {"time": "timestamp", "datetime": "timestamp", "ts": "timestamp", "o": "open", "h": "high", "l": "low",
           "c": "close", "v": "volume", "vol": "volume", "tick_volume": "volume", "tickvol": "volume"}


def home() -> Path:
    p = Path(os.environ.get("OPENTERMINAL_HOME", Path.home() / ".terminal-open-source"))
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """UTC, sorted, unique, numeric. Impossible bars raise instead of being silently repaired."""
    df = df.rename(columns=lambda c: str(c).strip().strip("<>").lower().replace(" ", "_"))
    if "date" in df and "time" in df and df["time"].astype(str).str.match(r"\d{4}-\d\d-\d\d|\d{10}").all():
        df = df.drop(columns="date")  # the time already says the day
    elif "date" in df and "time" in df:
        df = df.assign(timestamp=df["date"].astype(str) + " " + df["time"].astype(str)).drop(columns=["date", "time"])
    elif "date" in df and "timestamp" not in df:
        df = df.rename(columns={"date": "timestamp"})
    df = df.rename(columns={k: v for k, v in ALIASES.items() if k in df and v not in df})
    missing = [c for c in COLUMNS[:5] if c not in df]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if "volume" not in df:
        df = df.assign(volume=0.0)
    out = df[COLUMNS].copy()
    ts = out["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ns" if ts.max() > 1e17 else "us" if ts.max() > 1e14 else "ms" if ts.max() > 1e11 else "s"
        out["timestamp"] = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        if not pd.api.types.is_datetime64_any_dtype(ts):
            ts = ts.astype(str).str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True)
        out["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce", format=None)
    for c in COLUMNS[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    if (quick := native.normalize(out)) is not None:  # the same rules as below. A series it refuses comes back here, to say why
        quick.attrs = dict(out.attrs)
        return quick
    out["volume"] = out["volume"].fillna(0.0)
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError("no usable bar")
    # Adjusted prices carry rounding dust (1e-16): the range is widened by that much and no more. Real errors still raise.
    top, bottom = out[["open", "close"]].max(axis=1), out[["open", "close"]].min(axis=1)
    dust = out["close"].abs() * 1e-9
    out["high"] = out["high"].where((out["high"] >= top) | (top - out["high"] > dust), top)
    out["low"] = out["low"].where((out["low"] <= bottom) | (out["low"] - bottom > dust), bottom)
    bad = int(invalid_bars(out).sum())
    if bad:
        raise ValueError(f"{bad} impossible bars (high/low do not contain open/close, or price <= 0)")
    out["timestamp"] = out["timestamp"].astype("datetime64[ns, UTC]")
    return out


def day_bars(df: pd.DataFrame) -> pd.DataFrame:
    """One convention for daily bars: the day that is traded, at 00:00 UTC. Sources stamp a session with its first hour, in New York, London, Paris or Hong Kong time:
    the day is the one that holds the middle of the 24 hours that follow. A Sunday evening that comes after a closed Saturday belongs to Monday, as on every trading platform."""
    t = (df["timestamp"] + pd.Timedelta(hours=12)).dt.floor("D")
    df = df.assign(timestamp=t).sort_values("timestamp", kind="stable")
    t = df["timestamp"]
    eve = (t.dt.day_of_week == 6) & (t.diff() > pd.Timedelta(days=1))
    if not eve.any() and t.is_unique:
        return df.reset_index(drop=True)
    df["timestamp"] = t.where(~eve, t + pd.Timedelta(days=1))
    return df.groupby("timestamp", as_index=False).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})


def invalid_bars(df: pd.DataFrame) -> pd.Series:
    body = df[["open", "close"]]
    return (df["high"] < body.max(axis=1)) | (df["low"] > body.min(axis=1)) | (df["low"] <= 0)


def read_csv(raw: bytes) -> pd.DataFrame:
    if (quick := native.read_csv(raw)) is not None:
        return quick
    text = None
    for enc in (("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "latin-1")):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text or not text.strip():
        raise ValueError("empty or unreadable file")
    first = text.lstrip().splitlines()[0]
    sep = max(",;\t", key=first.count)
    if re.match(r"^\d{4}[.\-/]\d", first):  # MetaTrader export without header
        names = ["timestamp", "open", "high", "low", "close", "volume"]
        if re.match(r"^\S+" + re.escape(sep) + r"\d{1,2}:\d{2}", first):
            names = ["date", "time", *names[1:]]
        df = pd.read_csv(io.StringIO(text), sep=sep, header=None)
        df = df.iloc[:, :len(names)]
        df.columns = names[:df.shape[1]]
    else:
        df = pd.read_csv(io.StringIO(text), sep=sep)
    return normalize(df)


def quality(df: pd.DataFrame) -> dict:
    if (quick := native.quality(df)) is not None:
        usual, gaps, longest, flat, spikes, silent = quick
        return {"bars": len(df), "start": df["timestamp"].iloc[0].isoformat(), "end": df["timestamp"].iloc[-1].isoformat(), "step_seconds": usual, "gaps": gaps,
                "longest_gap_hours": round(longest / 3600, 2), "flat_bars": flat, "suspicious_spikes": spikes, "zero_volume_bars": silent}
    step = df["timestamp"].diff().dt.total_seconds().dropna()
    usual = float(step.median()) if len(step) else 0.0
    # A market closed on Saturdays is not missing bars at the weekend.
    start = df["timestamp"].shift().iloc[1:]
    late = step > usual * 1.5
    if not (df["timestamp"].dt.day_of_week == 5).any():
        saturday = start.dt.normalize() + pd.to_timedelta((5 - start.dt.day_of_week) % 7, unit="D")
        late &= ~((saturday > start) & (saturday < df["timestamp"].iloc[1:]) & (step <= 5 * 86400))
    wicks = (df["high"] - df["low"]) / df["close"]
    limit = wicks.median() * 25
    return {
        "bars": len(df), "start": df["timestamp"].iloc[0].isoformat(), "end": df["timestamp"].iloc[-1].isoformat(),
        "step_seconds": usual,
        "gaps": int(late.sum()) if usual else 0,
        "longest_gap_hours": round(float(step.max()) / 3600, 2) if len(step) else 0.0,
        "flat_bars": int((df["high"] == df["low"]).sum()),
        "suspicious_spikes": int((wicks > limit).sum()) if limit > 0 else 0,
        "zero_volume_bars": int((df["volume"] == 0).sum()),
    }


def _path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.=-]{0,80}", name) or ".." in name:
        raise ValueError("invalid dataset name")
    folder = home() / "datasets"
    folder.mkdir(exist_ok=True)
    return folder / f"{name}.parquet"


def safe_name(*parts: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "-", "_".join(parts)).strip("-._")[:80] or "dataset"


def save(name: str, df: pd.DataFrame) -> str:
    path = _path(name)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return name


def load(name: str) -> pd.DataFrame:
    path = _path(name)
    if not path.exists():
        raise KeyError(f"unknown dataset: {name}")
    return pd.read_parquet(path)


_extents: dict[tuple, tuple] = {}


def extent(name: str) -> tuple[int, str, str]:
    """Number of bars, first and last date, read once per version of the file."""
    path = _path(name)
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _extents:
        ts = pd.read_parquet(path, columns=["timestamp"])["timestamp"]
        if len(_extents) > 500:
            _extents.clear()
        _extents[key] = (len(ts), ts.iloc[0].isoformat(), ts.iloc[-1].isoformat())
    return _extents[key]


def set_source(name: str, connector: str, symbol: str, tf: str, repaired: int = 0) -> None:
    """Remembers where a series comes from, without losing the use the user chose for it."""
    old = source(name) or {}
    _path(name).with_suffix(".json").write_text(json.dumps({"connector": connector, "symbol": symbol, "tf": tf, "repaired": max(repaired, old.get("repaired", 0)),
                                                          **({"use": old["use"]} if "use" in old else {})}))


def set_use(name: str, use: str) -> None:
    """`live`: this series is kept for live prices and never offered for a backtest. `both` gives it back."""
    old = source(name)
    if old is None:
        raise ValueError("an imported file has no live prices")
    if use not in ("live", "both"):
        raise ValueError("use is live or both")
    _path(name).with_suffix(".json").write_text(json.dumps({**old, "use": use}))


def source(name: str) -> dict | None:
    """Where a series comes from. None for an imported file."""
    f = _path(name).with_suffix(".json")
    return json.loads(f.read_text()) if f.exists() else None


def repair(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Prices no one could trade: a wick or an open beyond half or double both the close before and the close of the bar.
    A move that lasts (a split, a crash) is left alone. Returns the bars and how many were repaired, never done in silence."""
    c = df["close"].to_numpy(float)
    if len(df) < 3:
        return df, 0
    c = c.copy()
    near = np.minimum(np.r_[c[0], c[:-1]], np.r_[c[1:], c[-1]]), np.maximum(np.r_[c[0], c[:-1]], np.r_[c[1:], c[-1]])
    lost = (c < near[0] / 2) | (c > near[1] * 2)  # the close itself is alone, the bars on both sides agree
    c[lost] = near[0][lost]
    before = np.r_[c[0], c[:-1]]
    floor, roof = np.minimum(before, c), np.maximum(before, c)
    o, h, low = (df[k].to_numpy(float) for k in ("open", "high", "low"))
    o = np.where((o < floor / 2) | (o > roof * 2), before, o)
    h2 = np.where(h > roof * 2, np.maximum(o, c), h)
    l2 = np.where(low < floor / 2, np.minimum(o, c), low)
    new = df.assign(open=o, high=np.maximum(h2, np.maximum(o, c)), low=np.minimum(l2, np.minimum(o, c)), close=c)
    changed = (new[["open", "high", "low", "close"]].to_numpy() != df[["open", "high", "low", "close"]].to_numpy()).any(axis=1)
    return new, int(changed.sum())


def merge(name: str, df: pd.DataFrame) -> str:
    """Adds bars to a stored series without losing the older ones. Two pieces that do not touch are never glued:
    the new one takes the place, and the older one is kept aside in the `replaced` folder."""
    if _path(name).exists():
        old = load(name)
        step = df["timestamp"].diff().median()
        if len(df) > 1 and step >= pd.Timedelta(days=1):  # series stored before the days had one convention
            old = day_bars(old)
        if df["timestamp"].iloc[0] <= old["timestamp"].iloc[-1] + 3 * step and df["timestamp"].iloc[-1] >= old["timestamp"].iloc[0] - 3 * step:
            df = normalize(pd.concat([old, df], ignore_index=True))
        else:
            aside = _path(name).parent / "replaced"
            aside.mkdir(exist_ok=True)
            old.to_parquet(aside / f"{name}.{old['timestamp'].iloc[-1]:%Y%m%d}.parquet")
    return save(name, df)


def set_aside(name: str, n: int, df: pd.DataFrame) -> None:
    """One piece of a long download, on disk as soon as it is read. The series itself is written once, at the end."""
    folder = _path(name).parent / "pieces"
    folder.mkdir(exist_ok=True)
    tmp = folder / f"{name}.{n:04d}.tmp"
    df.to_parquet(tmp, index=False)
    tmp.replace(tmp.with_suffix(".parquet"))


def aside(name: str) -> list[Path]:
    """The pieces of a download that has not been put in the series yet, in the order they were read."""
    return sorted(p for p in (_path(name).parent / "pieces").glob(f"{name}.*.parquet") if re.fullmatch(re.escape(name) + r"\.\d{4}", p.stem))


def names() -> list[str]:
    return sorted(p.stem for p in _path("x").parent.glob("*.parquet"))
