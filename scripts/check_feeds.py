"""Calls the public sources for real and prints what answers. Run it before a release: .venv/bin/python scripts/check_feeds.py"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait

import ccxt
import pandas as pd

from openterminal import connectors as c

QUOTES = ("USDT", "USD", "USDC", "EUR", "KRW", "JPY", "TRY", "BRL", "AUD")


def one(venue: str, bars: int = 700):
    t = time.time()
    try:
        ex, lock = c.exchange(venue)
        if not ex.has.get("fetchOHLCV"):
            return venue, "no candles", "", 0
        with lock:
            markets = ex.load_markets()
        pair = next((s for q in QUOTES for s in (f"BTC/{q}", f"BTC/{q}:{q}", f"BTC/{q}:BTC") if s in markets), None)
        if not pair:
            return venue, "no BTC pair", "", 0
        df = c.crypto(f"{venue}:{pair}", "1h", bars)
        age = (pd.Timestamp.now(tz="UTC") - df["timestamp"].iloc[-1]).total_seconds() / 3600
        state = "ok" if age < 3.1 and len(df) >= 100 else f"stale {age:.0f}h" if age >= 3.1 else "too short"
        return venue, state, f"{pair} {len(df)} bars, {time.time() - t:.1f}s", len(df)
    except Exception as e:
        return venue, f"{type(e).__name__}: {str(e)[:100]}".replace("\n", " "), "", 0


if __name__ == "__main__":
    names = sys.argv[1:] or ccxt.exchanges
    pool = ThreadPoolExecutor(40)
    done, late = wait([pool.submit(one, v) for v in names], timeout=100)
    rows = sorted(f.result() for f in done)
    for r in rows:
        print(*r[:3])
    good = [r[0] for r in rows if r[1] == "ok"]
    print(f"{len(good)} of {len(names)} answer, {len(late)} too slow", flush=True)
    print(repr(tuple(good)), flush=True)
    os._exit(0)
