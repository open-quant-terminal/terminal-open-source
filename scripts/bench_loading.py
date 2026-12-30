"""How long prices take to load, with the Python code and with the Rust core. Made-up files, a temporary folder, no network.

    python scripts/bench_loading.py             under a minute
    python scripts/bench_loading.py --network   also reads 12 real months of the Binance archive, one file at a time then eight
"""
from __future__ import annotations

import atexit
import io
import lzma
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from datetime import UTC, datetime, timedelta


def own_folder() -> None:
    """An empty data folder, removed at the end. The user's own is never touched."""
    os.environ["OPENTERMINAL_HOME"] = folder = tempfile.mkdtemp(prefix="bench-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)


own_folder()

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from openterminal import api, connectors, data, feeds, native  # noqa: E402

CORE = native.core


def bars(n: int) -> pd.DataFrame:
    r = np.random.default_rng(1)
    c = np.round(100 * np.exp(np.cumsum(r.normal(0, 1e-4, n))), 5)
    o = np.r_[100, c[:-1]]
    return pd.DataFrame({"timestamp": pd.date_range("2017-01-01", periods=n, freq="min", tz="UTC").as_unit("ns"), "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01,
                         "close": c, "volume": r.integers(0, 999, n).astype(float)})


def clock(work, core, times: int = 3) -> float:
    native.core, best = core, float("inf")
    try:
        for _ in range(times):
            t = time.perf_counter()
            work()
            best = min(best, time.perf_counter() - t)
    finally:
        native.core = CORE
    return best * 1000


def line(label: str, before: float, after: float | None) -> None:
    print(f"{label:<62}{before:>9.0f} ms" + (f"{after:>9.0f} ms{before / after:>7.1f} x" if after else "   (Rust core not built)"), flush=True)


def both(label: str, work, times: int = 3) -> None:
    line(label, clock(work, None, times), clock(work, CORE, times) if CORE else None)


def open_series(name: str):
    web = TestClient(api.app)

    def work():
        api._caches.clear()
        assert web.get(f"/api/datasets/{name}").status_code == 200
    return work


def fill_dukascopy(files: int) -> None:
    """The cache of a series already read: only the opening of the files is measured."""
    r, day = np.random.default_rng(2), datetime.now(UTC).date()
    while files:
        a = np.zeros(1440, feeds._BAR)
        a["t"], a["volume"] = np.arange(1440) * 60, 1
        a["open"] = a["close"] = 110_000 + np.cumsum(r.integers(-3, 4, 1440))
        a["high"], a["low"] = a["open"] + r.integers(0, 9, 1440), a["open"] - r.integers(0, 9, 1440)
        if day.weekday() != 5:
            feeds._keep(feeds._duka_kept(f"EURUSD/{day.year}/{day.month - 1:02d}/{day.day:02d}/BID_candles_min_1.bi5"), lzma.compress(a.tobytes(), format=lzma.FORMAT_ALONE, preset=1))
            files -= 1
        day -= timedelta(days=1)


def month_zips(d: pd.DataFrame, months: int) -> list[bytes]:
    out = []
    for i in range(months):
        f, part = io.BytesIO(), d.iloc[i * 43_200:(i + 1) * 43_200]
        with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("x.csv", part.assign(timestamp=part["timestamp"].astype("int64") // 10**6, a=1, b=2).to_csv(index=False, header=False))
        out.append(f.getvalue())
    return out


def rewrite_each_time(kept: pd.DataFrame, pieces: list[pd.DataFrame]) -> None:
    """What the terminal did before: the whole series sorted, checked and written after each window."""
    for p in pieces:
        kept = data.normalize(pd.concat([p, kept], ignore_index=True))
        data.save("old", kept)


def write_once(kept: pd.DataFrame, pieces: list[pd.DataFrame]) -> None:
    for i, p in enumerate(pieces):
        data.set_aside("new", i, p)
        kept, _ = connectors.join(kept, p)
    data.save("new", kept)
    for p in data.aside("new"):
        p.unlink()


def network() -> None:
    """The same 12 months, never kept on disk between two readings."""
    for crowd in (1, 8):
        own_folder()
        feeds.ARCHIVE_CROWD, feeds._archive_turns = crowd, threading.BoundedSemaphore(crowd)
        t = time.perf_counter()
        n = len(feeds.binance_archive("ETH/USDT", "1m", 500_000))
        print(f"Binance archive, {n} bars, {crowd} file(s) at a time {time.perf_counter() - t:.1f} s")


def main() -> None:
    d = bars(3_600_000)
    print(f"{'':<62}{'Python':>12}{'Rust':>12}")
    data.save("small", d.tail(100_000).reset_index(drop=True))
    data.save("large", d)
    both("Open a series, 100 000 bars", open_series("small"))
    both("Open a series, 3 600 000 bars", open_series("large"))
    raw = d.head(370_000).assign(timestamp=lambda x: x["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(index=False).encode()
    both(f"Read a CSV, 370 000 bars, {len(raw) / 1e6:.0f} MB", lambda: data.read_csv(raw))
    zips = month_zips(d, 24)
    both("Open 24 Binance months, 1 036 800 bars", lambda: data.normalize(pd.concat(feeds._archive_files([(None, z) for z in zips]), ignore_index=True)), 1)
    fill_dukascopy(400)
    first = httpx.MockTransport(lambda r: httpx.Response(404))
    feeds.transport = first
    both("Open 390 Dukascopy days already on disk", lambda: feeds.dukascopy("EURUSD", "1m", 390 * 1440), 1)
    feeds.transport = None
    kept, pieces = d.tail(1000).reset_index(drop=True), [d.iloc[max(0, e - 366_000):e].reset_index(drop=True) for e in range(len(d), 0, -360_000)]
    old = clock(lambda: rewrite_each_time(kept, pieces), None, 1)
    print(f"\n{'Ten years in 10 windows, joined and written':<62}")
    line("  whole series written each time, then only once (Python)", old, clock(lambda: write_once(kept, pieces), None, 1))
    if CORE:
        line("  whole series written each time, then only once (Rust)", old, clock(lambda: write_once(kept, pieces), CORE, 1))
    if "--network" in sys.argv:
        print()
        network()


if __name__ == "__main__":
    main()
