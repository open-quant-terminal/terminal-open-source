"""More price sources: paid data vendors, CFD brokers and futures prop-firm platforms.

Everything here only READS prices and account balances. No function in this file can send an order.
Secrets come from the user's own key file and are never put in an error message.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import csv
import io
import json
import logging
import lzma
import os
import re
import sys
import threading
import time
import uuid
import zipfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd

from . import native
from .common import closed_only, forming, get_key, tell
from .data import TIMEFRAMES, day_bars, home, normalize, swap

TOKENS: dict[str, tuple[float, dict]] = {}  # login results kept in memory only
_login = threading.RLock()
transport: httpx.BaseTransport | None = None  # replaced by the tests


class FeedError(ValueError):
    pass


class Busy(FeedError):
    """The source asks for a pause: what is already read is kept, asking again at once is useless."""


def client(base: str = "", **kw) -> httpx.Client:
    return httpx.Client(base_url=base, timeout=30, transport=transport, follow_redirects=False, **kw)


def ask(http: httpx.Client, method: str, path: str, who: str, **kw):
    """JSON answer, or a sentence the user can act on. The address is left out: it can hold a key."""
    try:
        r = http.request(method, path, **kw)
    except httpx.HTTPError as e:
        raise FeedError(f"{who} cannot be reached ({type(e).__name__})") from None
    if r.status_code in (401, 403):
        raise FeedError(f"{who} refused the login or the key ({r.status_code}): check them in Connections")
    if r.status_code == 429:
        raise FeedError(f"{who}: too many requests, wait a minute")
    try:
        body = r.json()
    except ValueError:
        body = None
    if r.status_code >= 400 or body is None:
        why = next((str(body[k]) for k in ("message", "errorCode", "error", "detail") if body.get(k)), "") if isinstance(body, dict) else ""
        raise FeedError(f"{who} answered {r.status_code} {why[:160]}".strip())
    return body


def remember(name: str, seconds: float, make) -> dict:
    """One login at a time. A refused login is not sent again for 10 minutes: repeated failures lock an account."""
    with _login:
        if name not in TOKENS or TOKENS[name][0] < time.time():
            try:
                TOKENS[name] = (time.time() + seconds, make())
            except FeedError as e:
                if "refused" in str(e):
                    TOKENS[name] = (time.time() + 600, {"refused": str(e)})
                raise
        got = TOKENS[name][1]
        if "refused" in got:
            raise FeedError(got["refused"])
        return got


def finish(rows, tf: str, bars: int, who: str, symbol: str, session: str = "") -> pd.DataFrame:
    """Every source ends here: a bar carries its OPEN time in UTC, a daily bar its trading day (data.day_bars). `session` names the market whose hours tell
    whether a source that does not say it stamps its bars with their end."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if df.empty:
        raise FeedError(f"{who} returned no price for {symbol}: check the symbol")
    df = normalize(df)
    if tf == "1d":
        df = day_bars(df)
    elif session and stamped_at_end(df["timestamp"], TIMEFRAMES[tf], session):
        df = df.assign(timestamp=df["timestamp"] - pd.Timedelta(seconds=TIMEFRAMES[tf]))
    return closed_only(df, tf).tail(bars).reset_index(drop=True)


SESSIONS = {"futures": (("18:00", "17:00"),), "us": (("09:30", "16:00"), ("04:00", "20:00"))}  # New York time: opening, closing


def stamped_at_end(ts: pd.Series, step: int, session: str) -> bool:
    """The first minute of a session only appears in series stamped with the open, the closing time only in series stamped with the end."""
    if step > 3600:
        return False
    ny = ts.dt.tz_convert("America/New_York")
    clock, days = ny.dt.strftime("%H:%M"), ny.dt.date.nunique()

    def seen(at: str) -> float:
        return float((clock == at).sum()) / days
    for first, last in SESSIONS[session]:
        after = (pd.Timestamp(f"2000-01-01 {last}") + pd.Timedelta(seconds=step)).strftime("%H:%M")
        if days >= 3 and seen(last) > 0.4 and seen(first) < 0.05 and seen(after) < 0.05:
            return True
    return False


def by_hour(read):
    """4h bars open at 0, 4, 8, 12, 16 and 20 h UTC for every source. Brokers start theirs at 17 h or midnight in New York, or on their own server's clock, which moves
    with summer time: they are rebuilt here from the 1h bars."""
    @wraps(read)
    def ask_hours(symbol: str, tf: str, bars: int) -> pd.DataFrame:
        return four_hours(read(symbol, "1h", bars * 4 + 4), bars) if tf == "4h" else read(symbol, tf, bars)
    return ask_hours


def four_hours(small: pd.DataFrame, bars: int, tf: str = "4h") -> pd.DataFrame:
    """The first group is left out when its beginning is missing. Shares open at half past: the last hour of a group ends half an hour after it."""
    df, late = resample(small, tf), pd.Timedelta(seconds=int(small["timestamp"].iloc[-1].timestamp()) % 3600)
    if len(df) > 1 and df["timestamp"].iloc[0] != small["timestamp"].iloc[0]:
        df = df.iloc[1:]
    return closed_only(df, tf, pd.Timestamp.now(tz="UTC") - late).tail(bars).reset_index(drop=True)


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Groups small bars into bigger ones, on UTC boundaries."""
    g = normalize(df).set_index("timestamp").resample(f"{TIMEFRAMES[tf]}s", origin="epoch")
    return g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"]).reset_index()


def span(tf: str, bars: int, open_share: float) -> datetime:
    """Start date wide enough for the hours when the market is closed."""
    return datetime.now(UTC) - timedelta(seconds=bars * TIMEFRAMES[tf] / (min(1, open_share * 3) if tf == "1d" else open_share)) - timedelta(days=5)


# ---------------------------------------------------------------- free archives, without any key

AGENT = {"User-Agent": "terminal-open-source/1.0"}
DUKASCOPY = "https://datafeed.dukascopy.com/datafeed"
DUKA_DAYS = 1600  # daily files one request may read, five years of minutes
_BAR = np.dtype([("t", ">i4"), ("open", ">i4"), ("close", ">i4"), ("low", ">i4"), ("high", ">i4"), ("volume", ">f4")])
# Dukascopy name: (label, kind, value of one point, first full year of hourly bars)
DUKA = {n: (label, kind, point, year) for kind, point, rows in (
    ("indices", 1e3, "USATECHIDXUSD=Nasdaq 100=2012 USA500IDXUSD=S&P 500=2012 USA30IDXUSD=Dow Jones=2013 USSC2000IDXUSD=Russell 2000=2019 DEUIDXEUR=DAX 40=2013 "
     "FRAIDXEUR=CAC 40=2012 EUSIDXEUR=Euro Stoxx 50=2012 GBRIDXGBP=FTSE 100=2012 JPNIDXJPY=Nikkei 225=2012"),
    ("metals", 1e3, "XAUUSD=Or=2003 XAGUSD=Argent=2003"),
    ("metals", 1e4, "COPPERCMDUSD=Cuivre=2012"),
    ("energy", 1e3, "LIGHTCMDUSD=Pétrole WTI=2012 BRENTCMDUSD=Pétrole Brent=2011"),
    ("energy", 1e4, "GASCMDUSD=Gaz naturel=2012"),
    ("forex", 1e5, "EURUSD=EUR/USD=2003 GBPUSD=GBP/USD=2003 AUDUSD=AUD/USD=2003 NZDUSD=NZD/USD=2003 USDCAD=USD/CAD=2003 USDCHF=USD/CHF=2003 EURGBP=EUR/GBP=2003 "
     "EURCHF=EUR/CHF=2003 EURAUD=EUR/AUD=2005 EURCAD=EUR/CAD=2005 GBPCHF=GBP/CHF=2003 AUDNZD=AUD/NZD=2006 AUDCAD=AUD/CAD=2005 GBPAUD=GBP/AUD=2006"),
    ("forex", 1e3, "USDJPY=USD/JPY=2003 EURJPY=EUR/JPY=2003 GBPJPY=GBP/JPY=2003 AUDJPY=AUD/JPY=2003 CHFJPY=CHF/JPY=2003 CADJPY=CAD/JPY=2004 NZDJPY=NZD/JPY=2006"),
    ("stocks", 1e3, "AAPLUSUSD=Apple=2017 MSFTUSUSD=Microsoft=2017 NVDAUSUSD=Nvidia=2017 TSLAUSUSD=Tesla=2017 AMZNUSUSD=Amazon=2017 SPYUSUSD=SPY=2017 QQQUSUSD=QQQ=2017"),
) for n, label, year in ((*x[:2], int(x[2])) for x in (r.split("=") for r in re.findall(r"\S+?=.+?=\d{4}", rows)))}
DUKA_NAMES = {"US100": "USATECHIDXUSD", "NAS100": "USATECHIDXUSD", "US500": "USA500IDXUSD", "SPX500": "USA500IDXUSD", "US30": "USA30IDXUSD", "US2000": "USSC2000IDXUSD",
              "GER40": "DEUIDXEUR", "DAX": "DEUIDXEUR", "FRA40": "FRAIDXEUR", "CAC": "FRAIDXEUR", "EU50": "EUSIDXEUR", "UK100": "GBRIDXGBP", "JPN225": "JPNIDXJPY",
              "COPPER": "COPPERCMDUSD", "WTI": "LIGHTCMDUSD", "USOIL": "LIGHTCMDUSD", "BRENT": "BRENTCMDUSD", "UKOIL": "BRENTCMDUSD", "NATGAS": "GASCMDUSD"}
_duka = threading.RLock()  # one request at a time for the whole program: measured on 30/12/2026, this server refuses a second connection
_duka_http: list[httpx.Client] = []


def _duka_kept(path: str) -> Path:
    return home() / "cache" / "dukascopy" / path


def _keep(kept: Path, raw: bytes) -> None:
    kept.parent.mkdir(parents=True, exist_ok=True)
    tmp = kept.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_bytes(raw)
    swap(tmp, kept)


def _duka_file(path: str, last: date) -> bytes:
    """One file of the archive. A finished period never changes: it is kept on disk and read once. An empty answer means that nothing was traded."""
    kept = _duka_kept(path)
    if kept.exists():
        return kept.read_bytes()
    with _duka:
        end = time.monotonic() + 150  # the first connection can take half a minute, the next files a tenth of a second
        for wait in (2, 5, 10, 20, 20, 0):
            if not _duka_http:
                _duka_http.append(client(headers=AGENT, limits=httpx.Limits(max_connections=1, keepalive_expiry=120)))  # opening one takes 6 to 40 seconds: kept open
            try:
                r = _duka_http[0].get(f"{DUKASCOPY}/{path}", timeout=60)
            except httpx.HTTPError:
                _duka_http.pop().close()
                r = None
            if r is not None and r.status_code in (200, 404):
                break
            if r is not None and r.status_code not in (429, 500, 502, 503, 504):
                raise FeedError(f"Dukascopy refuse la demande ({r.status_code}). Réessaie plus tard ou choisis une autre source")
            if not wait or time.monotonic() > end:
                raise Busy("Dukascopy est saturé. Ce qui est déjà lu est gardé. Relance dans quelques minutes pour continuer")
            time.sleep(wait)
        time.sleep(0.1)
    raw = r.content if r.status_code == 200 else b""
    if (datetime.now(UTC).date() - last).days > (1 if raw else 10):  # a recent hole can still be filled
        _keep(kept, raw)
    return raw


def _duka_bars(raw: bytes, start: date, point: float) -> pd.DataFrame | None:
    """Big-endian records: seconds since the start of the file, open, close, low, high, volume. Minutes without any quote are written flat with a zero volume: left out."""
    if not raw:
        return None
    try:
        a = np.frombuffer(lzma.decompress(raw), _BAR)
    except (lzma.LZMAError, ValueError):
        raise FeedError("Dukascopy a envoyé un fichier abîmé, réessaie") from None
    a = a[a["volume"] > 0]
    if not len(a):
        return None
    t0 = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp())
    return pd.DataFrame({"timestamp": a["t"].astype("int64") + t0, **{k: a[k].astype("float64") / point for k in ("open", "high", "low", "close")},
                         "volume": a["volume"].astype("float64")})


def undo_splits(df: pd.DataFrame) -> pd.DataFrame:
    """A share cut in ten opens the next session ten times lower: this bank leaves the jump in its prices. The older bars are divided, as on every chart.
    Only a jump between two sessions, within 5 % of a whole ratio from 2 to 50, is read as a split. Dividends are not adjusted."""
    df = df.reset_index(drop=True)
    o, c, t = df["open"].to_numpy(), df["close"].to_numpy(), df["timestamp"].to_numpy("int64")
    k = np.ones(len(df))
    for i in np.flatnonzero((t[1:] - t[:-1] > 3 * 3600) & ((o[1:] / c[:-1] < 0.55) | (o[1:] / c[:-1] > 1.9))) + 1:
        jump = c[i - 1] / o[i]
        ratio = round(jump) if jump > 1 else 1 / round(1 / jump)
        if 2 <= max(ratio, 1 / ratio) <= 50 and abs(jump / ratio - 1) < 0.05:
            k[:i] *= ratio
    return df.assign(**{x: df[x] / k for x in ("open", "high", "low", "close")}, volume=df["volume"] * k)


def dukascopy(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Dukascopy Bank, free archive: bid prices in UTC, minutes since 2003 for forex and metals. The volume is what this bank quoted, in its own units, not the volume of an exchange.
    Shares are adjusted for splits, not for dividends. Oil, gas and copper follow one futures contract after the other: the jump at each change is left as it is."""
    name = re.sub(r"[/\s_.-]", "", symbol.upper())
    name = DUKA_NAMES.get(name, name)
    if name not in DUKA:
        near = [n for n in (*DUKA, *DUKA_NAMES) if name[:3] in n][:6]
        raise FeedError(f"Dukascopy ne connaît pas {symbol}, choisis-le dans la liste" + (f" ({', '.join(near)})" if near else ""))
    _, _, point, first = DUKA[name]
    step, ahead, today = TIMEFRAMES[tf], tell.get(), datetime.now(UTC).date()
    parts: list[pd.DataFrame] = []

    def files() -> Iterator[tuple[str, date, date, bool]]:
        """Path, last day, first day, and whether it holds one day of minutes instead of one month of hours. The newest first."""
        day, read = today, 0
        while day >= date(first, 1, 1):
            small = step < 3600 or (day.year, day.month) == (today.year, today.month)  # the hourly file of a month comes with its end
            start = day if small else day.replace(day=1)
            if not (small and day.weekday() == 5):
                if step < 3600 and read >= DUKA_DAYS:
                    return
                path = f"{name}/{start.year}/{start.month - 1:02d}/"  # months start at 00
                yield path + (f"{start.day:02d}/BID_candles_min_1.bi5" if small else "BID_candles_hour_1.bi5"), day, start, small
                read += 1
            day = start - timedelta(days=1)

    def stop() -> bool:  # days without anything: before the first price
        return slots > bars + 1 or empty >= (15 if step < 3600 else 120)
    todo, slots, read, empty = files(), 0, 0, 0
    while not stop():
        batch, room, asked = [], bars + 2 - slots, 0
        for job in todo:  # enough files for what is left, never more than a few seconds of reading. Those on disk cost nothing
            batch.append(job)
            room -= (86400 if job[3] else 31 * 86400) // step or 1
            asked += not _duka_kept(job[0]).exists()
            if room <= 0 or asked >= 8 or len(batch) >= 64:
                break
        if not batch:
            break
        raws = [_duka_file(path, day) for path, day, _, _ in batch]
        found = native.bi5(raws, [int(datetime(j[2].year, j[2].month, j[2].day, tzinfo=UTC).timestamp()) for j in batch], point)
        for job, raw, df in zip(batch, raws, found, strict=True):
            if stop():
                break
            if df is None:
                df = _duka_bars(raw, job[2], point)
            read += 1
            if df is None or df.empty:
                empty += 1 if job[3] else 30
                continue
            empty = 0
            parts.append(df)
            n = np.unique(df["timestamp"].to_numpy() // step)  # a file holds whole days: no bar is shared by two files
            slots += len(n) if tf != "1d" else int(((n + 4) % 7 != 0).sum())  # Sunday evening makes no day of its own
        if ahead:
            ahead(min(1.0, max(slots / (bars + 2), read / DUKA_DAYS if step < 3600 else 0)))
    if not parts:
        raise FeedError(f"Dukascopy n'a rien renvoyé pour {symbol}")
    df = pd.concat(parts[::-1], ignore_index=True)  # files are in order, from the oldest to the newest
    if DUKA[name][1] == "stocks":
        df = undo_splits(df)
    if tf != "1m":
        df = resample(df, tf)
    return finish(df, tf, bars, "Dukascopy", symbol)


ARCHIVE = "https://data.binance.vision/data"
ARCHIVE_CROWD = 8  # files read at the same time, for the whole program
_archive_turns = threading.BoundedSemaphore(ARCHIVE_CROWD)


def _archive_rows(raw: bytes) -> pd.DataFrame:
    """Candles of one zip. Spot times are in microseconds since 2025, in milliseconds before. Futures files start with a title line."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open(z.namelist()[0]) as f:
        rows = [r[:6] for r in csv.reader(io.TextIOWrapper(f, "ascii")) if r and r[0].isdigit()]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    t = df["timestamp"].astype("int64")
    df["timestamp"] = t.where(t < 10**14, t // 1000)
    return df


def _archive_files(files: list[tuple[Path | None, bytes]]) -> list[pd.DataFrame]:
    """Opens the zips. A finished month is kept on disk once it has been read without error."""
    out = []
    for (kept, raw), df in zip(files, native.zips([raw for _, raw in files]), strict=True):
        try:
            df = _archive_rows(raw) if df is None else df
        except (zipfile.BadZipFile, zlib.error, EOFError, ValueError, IndexError):
            if kept:
                kept.unlink(missing_ok=True)
            raise FeedError("L'archive Binance a envoyé un fichier abîmé, réessaie") from None
        if kept and not kept.exists():
            _keep(kept, raw)
        out.append(df)
    return out


def binance_archive(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Binance public archive, up to yesterday. BTC/USDT is spot, BTC/USDT:USDT the perpetual contract. It also keeps coins that are no longer listed."""
    pair, _, perp = symbol.strip().upper().partition(":")
    name = re.sub(r"[^A-Z0-9]", "", pair)
    if not name:
        raise FeedError("Archive Binance, écris une paire, par exemple BTC/USDT")
    root = f"{ARCHIVE}/futures/um" if perp else f"{ARCHIVE}/spot"
    today, ahead, parts, got = datetime.now(UTC).date(), tell.get(), [], 0

    def read(http: httpx.Client, day: date, whole: bool) -> tuple[Path | None, bytes] | None:
        file = f"{name}-{tf}-{day:{'%Y-%m' if whole else '%Y-%m-%d'}}.zip"
        kept = home() / "cache" / "binance" / ("um" if perp else "spot") / name / tf / file if whole else None
        if kept and kept.exists():
            return kept, kept.read_bytes()
        for wait in (1, 3, 0):
            try:
                with _archive_turns:
                    r = http.get(f"{root}/{'monthly' if whole else 'daily'}/klines/{name}/{tf}/{file}")
            except httpx.HTTPError as e:
                if not wait:
                    raise FeedError(f"L'archive Binance ne répond pas ({type(e).__name__})") from None
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return kept, r.content
            if r.status_code < 500 and r.status_code != 429 or not wait:
                raise FeedError(f"L'archive Binance a répondu {r.status_code}. Réessaie plus tard")
            time.sleep(wait)

    def month(http: httpx.Client, first: date) -> list[tuple[Path | None, bytes]]:
        """The monthly file is published a few days after the end of the month: the daily ones stand in until then."""
        if (first.year, first.month) != (today.year, today.month) and (file := read(http, first, True)) is not None:
            return [file]
        if (today - first).days > 70:
            return []
        days = [d for i in range(31) if (d := first + timedelta(days=i)).month == first.month and d < today]
        with ThreadPoolExecutor(ARCHIVE_CROWD) as daily:
            return [x for x in daily.map(lambda d: read(http, d, False), days) if x is not None]
    with client(headers=AGENT) as http, ThreadPoolExecutor(ARCHIVE_CROWD) as pool:
        first, empty = today.replace(day=1), 0
        while got <= bars and first >= date(2017, 8, 1) and empty < 4:
            batch = []
            for _ in range(min(ARCHIVE_CROWD, 1 + int((bars - got) * TIMEFRAMES[tf] / 2_592_000))):
                batch.append(first)
                first = (first - timedelta(days=1)).replace(day=1)
            months = list(pool.map(lambda m: month(http, m), batch))
            tables = iter(_archive_files([file for files in months for file in files]))
            for files in months:
                found = [next(tables) for _ in files]
                empty = 0 if found else empty + 1
                if found:
                    parts.append(pd.concat(found, ignore_index=True) if len(found) > 1 else found[0])
                    got += len(parts[-1])
            if ahead:
                ahead(min(1.0, got / (bars + 1)))
    if not parts:
        raise FeedError(f"L'archive Binance n'a pas {symbol}. Vérifie la paire")
    df = finish(pd.concat(parts[::-1], ignore_index=True), tf, bars, "Archive Binance", symbol)
    cut = np.flatnonzero(df["timestamp"].diff() > pd.Timedelta(days=5))  # trading stopped for days, then a new coin took the same name: never glued together
    return df.iloc[cut[-1]:].reset_index(drop=True) if len(cut) else df


# ---------------------------------------------------------------- Hyperliquid, free and without a key

HYPER = "https://api.hyperliquid.xyz/info"
HYPER_WS = "wss://api.hyperliquid.xyz/ws"
HYPER_BARS = 5000  # the exchange keeps its last 5000 candles of each size, nothing older


def hyper_coin(symbol: str) -> str:
    """BTC, xyz:SP500, or the names of the crypto library: BTC/USDC:USDC and XYZ-SP500/USDC:USDC. A market opened by someone else than the exchange has a prefix, in small letters."""
    base = symbol.strip().split("/")[0]
    if "/" in symbol and "-" in base:
        base = base.replace("-", ":", 1)
    dex, _, name = base.rpartition(":")
    if dex:
        return f"{dex.lower()}:{name.upper()}"
    return f"k{name[1:].upper()}" if name[:1].lower() == "k" and name[1:].upper() in ("PEPE", "SHIB", "BONK", "FLOKI", "LUNC", "DOGS", "NEIRO") else name.upper()


class _HyperStream:
    """Live candles by WebSocket for the charts on screen: one connection, closed two minutes after the last question.
    A series is only served from here once its history was read after the first message received, so that no bar can be missing between the two."""
    IDLE, SILENT = 120.0, 50.0

    def __init__(self):
        self.guard, self.subs, self.thread, self.heard = threading.Lock(), {}, None, 0.0

    def read(self, coin: str, tf: str, bars: int) -> list[dict] | None:
        with self.guard:
            s = self.subs.setdefault((coin, tf), {"rows": {}, "live": None, "seed": False, "sent": False, "asked": 0.0})
            s["asked"] = time.monotonic()
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self.run, daemon=True, name="hyperliquid")
                self.thread.start()
            if s["live"] is None or not s["seed"] or time.monotonic() - self.heard > self.SILENT or len(s["rows"]) < bars:
                return None
            return [s["rows"][t] for t in sorted(s["rows"])[-bars:]]

    def fill(self, coin: str, tf: str, rows: list[dict], began: float) -> None:
        with self.guard:
            s = self.subs.get((coin, tf))
            if s and s["live"] is not None and s["live"] < began:
                s["rows"] = {**{r["t"]: r for r in rows}, **{t: r for t, r in s["rows"].items() if t >= rows[-1]["t"]}}
                s["seed"] = True

    def take(self, m: dict) -> None:
        self.heard = time.monotonic()
        d = m.get("data")
        if m.get("channel") != "candle" or not isinstance(d, dict):
            return
        with self.guard:
            s = self.subs.get((d["s"], d["i"]))
            if s:
                s["rows"][d["t"]] = d
                s["live"] = s["live"] or self.heard
                for t in sorted(s["rows"])[:-6000]:
                    del s["rows"][t]

    def run(self) -> None:
        wait = 1.0
        while True:
            with self.guard:
                for k in [k for k, s in self.subs.items() if time.monotonic() - s["asked"] > self.IDLE]:
                    del self.subs[k]
                if not self.subs:
                    self.thread = None
                    return
                for s in self.subs.values():
                    s.update(live=None, seed=False, sent=False)
            try:
                with contextlib.closing(connect_ws(HYPER_WS)) as ws:
                    wait = 1.0
                    self.listen(ws)
            except Exception:  # cut or refused: the charts go on by asking, the line is opened again later
                time.sleep(wait)
                wait = min(30.0, wait * 2)

    def listen(self, ws) -> None:
        pinged = time.monotonic()
        while True:
            now = time.monotonic()
            with self.guard:
                late = [k for k, s in self.subs.items() if now - s["asked"] > self.IDLE]
                fresh = [k for k, s in self.subs.items() if not s["sent"] and k not in late]
                for k in late:
                    del self.subs[k]
                for k in fresh:
                    self.subs[k]["sent"] = True
                if not self.subs:
                    return
            for way, keys in (("unsubscribe", late), ("subscribe", fresh)):
                for coin, tf in keys:
                    ws.send(json.dumps({"method": way, "subscription": {"type": "candle", "coin": coin, "interval": tf}}))
            if now - pinged > 20:
                pinged = now
                ws.send(json.dumps({"method": "ping"}))
            try:
                self.take(json.loads(ws.recv(timeout=0.5)))
            except TimeoutError:
                continue


hyper_stream = _HyperStream()


def hyperliquid(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Hyperliquid perpetual contracts, crypto and the markets of others on it (xyz:SP500, xyz:GOLD, xyz:NVDA). Candles carry their open time in UTC."""
    coin, rows, live = hyper_coin(symbol), None, forming.get() and bars <= 1000
    if live:
        rows = hyper_stream.read(coin, tf, bars)
    if rows is None:
        now, began = int(time.time() * 1000), time.monotonic()
        with client() as http:
            for wait in (1, 3, 0):
                try:
                    r = http.post(HYPER, json={"type": "candleSnapshot", "req": {"coin": coin, "interval": tf, "startTime": now - (min(bars, HYPER_BARS) + 2) * TIMEFRAMES[tf] * 1000, "endTime": now}})
                except httpx.HTTPError as e:
                    if not wait:
                        raise FeedError(f"Hyperliquid est injoignable ({type(e).__name__}). Vérifie ta connexion.") from None
                else:
                    if r.status_code == 200:
                        rows = r.json() or []
                        break
                    if r.status_code == 500:  # what this exchange answers for a name it does not know
                        raise FeedError(f"Hyperliquid ne connaît pas {symbol}. Choisis le marché dans la liste.")
                    if r.status_code != 429 and r.status_code < 500 or not wait:
                        raise FeedError("Hyperliquid reçoit trop de demandes. Attends une minute." if r.status_code == 429 else f"Hyperliquid a répondu {r.status_code}. Réessaie plus tard.")
                time.sleep(wait)
        if not rows:
            raise FeedError(f"Hyperliquid n'a aucun prix pour {symbol}. Choisis le marché dans la liste.")
        if live:
            hyper_stream.fill(coin, tf, rows, began)
    return finish([{"timestamp": r["t"], "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"], "volume": r["v"]} for r in rows], tf, bars, "Hyperliquid", symbol)


# ---------------------------------------------------------------- data vendors

@by_hour
def twelvedata(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    step = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1day"}[tf]
    with client("https://api.twelvedata.com") as http:
        d = ask(http, "GET", "/time_series", "Twelve Data", params={"symbol": symbol, "interval": step, "outputsize": min(bars + 1, 5000), "timezone": "UTC",
                                                                     "apikey": get_key("TWELVEDATA_API_KEY")})
    if d.get("status") == "error":
        raise FeedError(f"Twelve Data: {str(d.get('message', ''))[:160].replace(get_key('TWELVEDATA_API_KEY'), '***')}")
    return finish(d.get("values", []), tf, bars, "Twelve Data", symbol, "us" if symbol.isalpha() else "")


@by_hour
def massive(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Massive, formerly Polygon.io. Stocks AAPL, forex C:EURUSD, crypto X:BTCUSD, indices I:NDX."""
    n, unit = {"1m": (1, "minute"), "5m": (5, "minute"), "15m": (15, "minute"), "30m": (30, "minute"), "1h": (1, "hour"), "4h": (4, "hour"), "1d": (1, "day")}[tf]
    start = span(tf, bars, 0.4 if symbol[:2] in ("C:", "X:") else 0.12)
    path = f"/v2/aggs/ticker/{quote(symbol.upper(), safe=':')}/range/{n}/{unit}/{start:%Y-%m-%d}/{datetime.now(UTC):%Y-%m-%d}"
    rows: list = []
    params: dict = {"adjusted": "true", "sort": "asc", "limit": 50000}
    with client("https://api.massive.com", headers={"Authorization": f"Bearer {get_key('MASSIVE_API_KEY')}"}) as http:
        for _ in range(40):
            d = ask(http, "GET", path, "Massive (Polygon)", params=params)
            rows += d.get("results") or []
            if not d.get("next_url"):
                break
            nxt = httpx.URL(d["next_url"])
            path, params = nxt.path, dict(nxt.params)
    return finish([{"timestamp": r["t"], "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"], "volume": r.get("v", 0)} for r in rows], tf, bars,
                  "Massive (Polygon)", symbol)


@by_hour
def tiingo(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """US stocks AAPL, forex fx:eurusd, crypto crypto:btcusd."""
    kind, _, name = symbol.rpartition(":")
    step = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1hour", "4h": "4hour", "1d": "1day"}[tf]
    params = {"startDate": f"{span(tf, bars, 0.4 if kind else 0.12):%Y-%m-%d}", "resampleFreq": step}
    with client("https://api.tiingo.com", headers={"Authorization": f"Token {get_key('TIINGO_API_KEY')}"}) as http:
        if kind == "fx":
            rows = ask(http, "GET", f"/tiingo/fx/{quote(name.lower(), safe='')}/prices", "Tiingo", params=params)
        elif kind == "crypto":
            d = ask(http, "GET", "/tiingo/crypto/prices", "Tiingo", params={**params, "tickers": name.lower()})
            rows = d[0]["priceData"] if d else []
        elif tf == "1d":
            rows = ask(http, "GET", f"/tiingo/daily/{quote(name, safe='')}/prices", "Tiingo", params={"startDate": params["startDate"]})
            rows = [{"date": r["date"], **{k: r[f"adj{k.title()}"] for k in ("open", "high", "low", "close", "volume")}} for r in rows]
        else:
            rows = ask(http, "GET", f"/iex/{quote(name, safe='')}/prices", "Tiingo", params={**params, "columns": "open,high,low,close,volume"})
    return finish([{"timestamp": r["date"], **{k: r.get(k, 0) for k in ("open", "high", "low", "close", "volume")}} for r in rows], tf, bars, "Tiingo", symbol,
                  "" if kind else "us")


def eodhd(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """AAPL.US, EURUSD.FOREX, BTC-USD.CC, GSPC.INDX"""
    key, name = {"api_token": get_key("EODHD_API_KEY"), "fmt": "json"}, quote(symbol, safe="")
    with client("https://eodhd.com") as http:
        if tf == "1d":
            rows = ask(http, "GET", f"/api/eod/{name}", "EODHD", params={**key, "from": f"{span(tf, bars, 0.2):%Y-%m-%d}"})
            out = []
            for r in rows:
                k = r["adjusted_close"] / r["close"] if r.get("close") else 1  # the open, high and low are given unadjusted
                out.append({"timestamp": r["date"], "open": r["open"] * k, "high": r["high"] * k, "low": r["low"] * k, "close": r["adjusted_close"], "volume": r["volume"]})
            return finish(out, tf, bars, "EODHD", symbol)
        base, days = {"1m": ("1m", 119), "5m": ("5m", 599), "15m": ("5m", 599), "30m": ("5m", 599), "1h": ("1h", 7199), "4h": ("1h", 7199)}[tf]
        start = max(span(tf, bars, 0.12), datetime.now(UTC) - timedelta(days=days))
        rows = ask(http, "GET", f"/api/intraday/{name}", "EODHD", params={**key, "interval": base, "from": int(start.timestamp()), "to": int(time.time())})
    df = pd.DataFrame([{"timestamp": r["timestamp"], **{k: r[k] for k in ("open", "high", "low", "close", "volume")}} for r in rows if r.get("close")])
    return finish(df if df.empty or base == tf else resample(df, tf), tf, bars, "EODHD", symbol)


def alphavantage(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """US stocks. The free key gives the last 100 bars only and 25 requests a day."""
    if tf == "4h":
        raise FeedError("Alpha Vantage has no 4h bars: use 1h or 1d")
    step = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "60min"}.get(tf)
    q = {"function": "TIME_SERIES_INTRADAY", "symbol": symbol, "interval": step} if step else {"function": "TIME_SERIES_DAILY", "symbol": symbol}
    if bars > 100:
        q["outputsize"] = "full"
    with client("https://www.alphavantage.co") as http:
        d = ask(http, "GET", "/query", "Alpha Vantage", params={**q, "apikey": get_key("ALPHAVANTAGE_API_KEY")})
    series = next((v for k, v in d.items() if k.startswith("Time Series")), None)
    if series is None:
        raise FeedError("Alpha Vantage gave no price: wrong symbol, daily limit reached, or more than 100 bars asked with a free key")
    df = pd.DataFrame([{"timestamp": t, **{k[3:]: float(v) for k, v in r.items()}} for t, r in series.items()])
    if step:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    out = finish(df, tf, bars, "Alpha Vantage", symbol, "us")
    if not step:
        out.attrs["note"] = "Alpha Vantage donne ici les prix de l'époque : une division de l'action y ressemble à un krach. Pour un backtest en jours, prends plutôt Yahoo."
    return out


def databento(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """CME futures. NQ.v.0 is the most traded Nasdaq contract. Billed by Databento according to the volume read."""
    schema = "ohlcv-1m" if TIMEFRAMES[tf] < 3600 else "ohlcv-1h" if tf != "1d" else "ohlcv-1d"
    data = {"dataset": "GLBX.MDP3", "symbols": symbol, "stype_in": "continuous" if re.search(r"\.[cvn]\.\d+$", symbol) else "raw_symbol", "schema": schema,
            "start": f"{span(tf, bars, 0.6):%Y-%m-%dT%H:%M}", "encoding": "json", "pretty_px": "true", "pretty_ts": "true"}
    auth = base64.b64encode(f"{get_key('DATABENTO_API_KEY')}:".encode()).decode()
    with client("https://hist.databento.com", headers={"Authorization": f"Basic {auth}"}) as http:
        # Without an end, one minute only is read. The end cannot be later than what this market has in store.
        ready = pd.Timestamp(ask(http, "GET", "/v0/metadata.get_dataset_range", "Databento", params={"dataset": data["dataset"]})["end"]).tz_convert("UTC")
        data["end"] = f"{min(ready, pd.Timestamp.now(tz='UTC')):%Y-%m-%dT%H:%M}"
        try:
            r = http.post("/v0/timeseries.get_range", data=data, timeout=120)
        except httpx.HTTPError as e:
            raise FeedError(f"Databento cannot be reached ({type(e).__name__})") from None
    if r.status_code >= 400:
        try:
            why = r.json()["detail"]
            why = why.get("message", "") if isinstance(why, dict) else str(why)
        except (ValueError, KeyError):
            why = ""
        raise FeedError(f"Databento answered {r.status_code} {why[:200]}".strip())
    rows = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    df = pd.DataFrame([{"timestamp": x["hd"]["ts_event"], **{k: float(x[k]) for k in ("open", "high", "low", "close", "volume")}} for x in rows])
    return finish(df if df.empty or tf in ("1m", "1h", "1d") else resample(df, tf), tf, bars, "Databento", symbol)


# ---------------------------------------------------------------- CFD brokers

def first_that_works(places: tuple[str, ...], login):
    """The same login page exists for demo and real accounts: the user does not have to know which one they have."""
    error = None
    for p in places:
        try:
            return login(p)
        except FeedError as e:
            error = error or e
            if "cannot be reached" in str(e) or "too many" in str(e):
                break
    raise error


def _capital_login() -> dict:
    head = {"X-CAP-API-KEY": get_key("CAPITAL_API_KEY")}
    body = {"identifier": get_key("CAPITAL_LOGIN"), "password": get_key("CAPITAL_PASSWORD"), "encryptedPassword": False}
    return first_that_works(("https://demo-api-capital.backend-capital.com", "https://api-capital.backend-capital.com"),
                            lambda base: _session(base, "/api/v1/session", head, body, "Capital.com"))


def _ig_login() -> dict:
    head = {"X-IG-API-KEY": get_key("IG_API_KEY"), "Version": "2"}
    body = {"identifier": get_key("IG_LOGIN"), "password": get_key("IG_PASSWORD")}
    s = first_that_works(("https://demo-api.ig.com", "https://api.ig.com"), lambda base: _session(base, "/gateway/deal/session", head, body, "IG"))
    return {**s, "headers": {**s["headers"], "X-IG-API-KEY": head["X-IG-API-KEY"]}}


def _session(base: str, path: str, head: dict, body: dict, who: str) -> dict:
    with client(base) as http:
        try:
            r = http.post(path, headers=head, json=body)
        except httpx.HTTPError as e:
            raise FeedError(f"{who} cannot be reached ({type(e).__name__})") from None
    if r.status_code >= 400 or "CST" not in r.headers:
        try:
            why = str(r.json().get("errorCode", ""))
        except ValueError:
            why = ""
        raise FeedError(f"{who} refused the login ({r.status_code}) {why[:120]}".strip())
    return {"base": base, "headers": {"CST": r.headers["CST"], "X-SECURITY-TOKEN": r.headers["X-SECURITY-TOKEN"]}}


def _bid_ask(p: dict) -> float:
    b, a = p.get("bid"), p.get("ask")
    return (b + a) / 2 if b is not None and a is not None else b if b is not None else a


def _cfd_prices(s: dict, path: str, tf: str, bars: int, who: str, version: dict, page: int) -> list:
    res = {"1m": "MINUTE", "5m": "MINUTE_5", "15m": "MINUTE_15", "30m": "MINUTE_30", "1h": "HOUR", "4h": "HOUR_4", "1d": "DAY"}[tf]
    rows: list = []
    end, empty = datetime.now(UTC), 0
    with client(s["base"], headers={**s["headers"], **version}) as http:
        while len(rows) < bars + 1:
            start = end - timedelta(seconds=TIMEFRAMES[tf] * page)
            q = {"resolution": res, "max": min(page, bars + 1) if page > 1000 else page, "from": f"{start:%Y-%m-%dT%H:%M:%S}", "to": f"{end:%Y-%m-%dT%H:%M:%S}"}
            try:
                got = ask(http, "GET", path, who, params=q)["prices"]
            except FeedError as e:
                if not rows or "answered 404" not in str(e) and "answered 400" not in str(e):
                    raise
                got = []
            empty = 0 if got else empty + 1
            if empty * TIMEFRAMES[tf] * page > 6 * 86400:  # longer than any closed weekend: nothing older
                break
            rows = got + rows
            end = start
            if (datetime.now(UTC) - end).total_seconds() > TIMEFRAMES[tf] * bars * 3 + 6 * 86400:
                break
    return [{"timestamp": p["snapshotTimeUTC"], "open": _bid_ask(p["openPrice"]), "high": _bid_ask(p["highPrice"]), "low": _bid_ask(p["lowPrice"]),
             "close": _bid_ask(p["closePrice"]), "volume": p.get("lastTradedVolume") or 0} for p in rows]


@by_hour
def capital(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    s = remember("capital", 480, _capital_login)
    return finish(_cfd_prices(s, f"/api/v1/prices/{quote(symbol, safe='')}", tf, bars, "Capital.com", {}, 1000), tf, bars, "Capital.com", symbol)


def ig(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """IG allows 10,000 bars a week: one request, never more than asked."""
    s = remember("ig", 3600, _ig_login)
    res = {"1m": "MINUTE", "5m": "MINUTE_5", "15m": "MINUTE_15", "30m": "MINUTE_30", "1h": "HOUR", "4h": "HOUR_4", "1d": "DAY"}[tf]
    with client(s["base"], headers={**s["headers"], "Version": "3"}) as http:
        got = ask(http, "GET", f"/gateway/deal/prices/{quote(symbol, safe='')}", "IG", params={"resolution": res, "max": min(bars + 1, 3000), "pageSize": 0})["prices"]
    return finish([{"timestamp": p["snapshotTimeUTC"], "open": _bid_ask(p["openPrice"]), "high": _bid_ask(p["highPrice"]), "low": _bid_ask(p["lowPrice"]),
                    "close": _bid_ask(p["closePrice"]), "volume": p.get("lastTradedVolume") or 0} for p in got], tf, bars, "IG", symbol)


def _tradelocker_login() -> dict:
    body = {"email": get_key("TRADELOCKER_EMAIL"), "password": get_key("TRADELOCKER_PASSWORD"), "server": get_key("TRADELOCKER_SERVER")}

    def login(base):
        with client(base) as http:
            t = ask(http, "POST", "/backend-api/auth/jwt/token", "TradeLocker", json=body)
            head = {"Authorization": f"Bearer {t['accessToken']}"}
            accounts = ask(http, "GET", "/backend-api/auth/jwt/all-accounts", "TradeLocker", headers=head)["accounts"]
            if not accounts:
                raise FeedError("TradeLocker: this login has no account")
            a = next((x for x in accounts if str(x.get("status", "ACTIVE")).upper() == "ACTIVE"), accounts[0])
            head["accNum"] = str(a["accNum"])
            names = ask(http, "GET", f"/backend-api/trade/accounts/{a['id']}/instruments", "TradeLocker", headers=head)["d"]["instruments"]
        return {"base": base, "headers": head, "account": a, "instruments": {i["name"].upper(): i for i in names}}
    return first_that_works(("https://demo.tradelocker.com", "https://live.tradelocker.com"), login)


@by_hour
def tradelocker(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    s = remember("tradelocker", 1500, _tradelocker_login)
    i = s["instruments"].get(symbol.upper())
    if i is None:
        near = [n for n in s["instruments"] if symbol.upper()[:3] in n][:6]
        raise FeedError(f"TradeLocker does not list {symbol}" + (f". Close names: {', '.join(near)}" if near else ""))
    route = next(r["id"] for r in i["routes"] if r["type"] == "INFO")
    q = {"tradableInstrumentId": i["tradableInstrumentId"], "routeId": route, "resolution": {"1h": "1H", "4h": "4H", "1d": "1D"}.get(tf, tf),
         "from": int(max(span(tf, min(bars, 12000), 0.6).timestamp(), time.time() - 19_900 * TIMEFRAMES[tf]) * 1000), "to": int(time.time() * 1000)}
    with client(s["base"], headers=s["headers"]) as http:
        d = ask(http, "GET", "/backend-api/trade/history", "TradeLocker", params=q).get("d") or {}
    rows = d.get("barDetails") or []
    return finish([{"timestamp": r["t"], "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"], "volume": r.get("v", 0)} for r in rows], tf, bars,
                  "TradeLocker", symbol)


def connect_ws(url: str):
    from websockets.sync.client import connect
    try:
        return connect(url, open_timeout=15, close_timeout=2, max_size=2**25)
    except Exception as e:
        raise FeedError(f"{httpx.URL(url).host} cannot be reached ({type(e).__name__})") from None


class _CTrader:
    """cTrader Open API, JSON over WebSocket."""

    def __init__(self, host: str):
        self.ws = connect_ws(f"wss://{host}:5036")

    def call(self, kind: int, **payload) -> dict:
        mid = uuid.uuid4().hex[:12]
        self.ws.send(json.dumps({"clientMsgId": mid, "payloadType": kind, "payload": payload}))
        end = time.monotonic() + 30
        while time.monotonic() < end:
            try:
                m = json.loads(self.ws.recv(timeout=30))
            except TimeoutError:
                break
            if m.get("clientMsgId") == mid:
                p = m.get("payload") or {}
                if m["payloadType"] in (50, 2142):
                    raise FeedError(f"cTrader refused: {p.get('errorCode', '')} {str(p.get('description', ''))[:160]}".strip())
                return p
        raise FeedError("cTrader did not answer")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.ws.close()


@by_hour
def ctrader(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    account = int(get_key("CTRADER_ACCOUNT_ID"))
    period, days = {"1m": (1, 35), "5m": (5, 35), "15m": (7, 365), "30m": (8, 365), "1h": (9, 365), "4h": (10, 365), "1d": (12, 1800)}[tf]

    def read(host):
        with _CTrader(host) as c:
            c.call(2100, clientId=get_key("CTRADER_CLIENT_ID"), clientSecret=get_key("CTRADER_CLIENT_SECRET"))
            c.call(2102, ctidTraderAccountId=account, accessToken=get_key("CTRADER_ACCESS_TOKEN"))
            listed = {s["symbolName"].upper(): s["symbolId"] for s in c.call(2114, ctidTraderAccountId=account)["symbol"]}
            if symbol.upper() not in listed:
                near = [n for n in listed if symbol.upper()[:3] in n][:6]
                raise FeedError(f"cTrader does not list {symbol}" + (f". Close names: {', '.join(near)}" if near else ""))
            rows: list = []
            end = int(time.time() * 1000)
            quiet = 0  # seconds in a row without a price
            for _ in range(40):
                start = end - min(days * 86400, TIMEFRAMES[tf] * 4000) * 1000
                got = c.call(2137, ctidTraderAccountId=account, fromTimestamp=start, toTimestamp=end, period=period, symbolId=listed[symbol.upper()]).get("trendbar") or []
                rows += got
                end = start
                quiet = 0 if got else quiet + min(days * 86400, TIMEFRAMES[tf] * 4000)
                if len(rows) > bars or quiet > 7 * 86400:
                    break
        out = []
        for b in rows:  # prices are integers, in 1/100000
            low = int(b["low"])
            o, h, k = (low + int(b.get(x, 0)) for x in ("deltaOpen", "deltaHigh", "deltaClose"))
            out.append({"timestamp": int(b["utcTimestampInMinutes"]) * 60, "open": o / 1e5, "high": h / 1e5, "low": low / 1e5, "close": k / 1e5, "volume": int(b["volume"])})
        return finish(out, tf, bars, "cTrader", symbol)
    if "ctrader" in TOKENS and TOKENS["ctrader"][0] > time.time():
        raise FeedError(TOKENS["ctrader"][1]["refused"])
    try:
        return first_that_works(("demo.ctraderapi.com", "live.ctraderapi.com"), read)
    except FeedError as e:
        if "AUTH" in str(e) or "TOKEN" in str(e):
            TOKENS["ctrader"] = (time.time() + 600, {"refused": str(e)})
        raise


# ---------------------------------------------------------------- MetaTrader 4 and 5, through files written by our Expert Advisor

BRIDGE = "terminal-open-source"


def bridge_folders() -> list[Path]:
    """MetaTrader's shared folder: the same on Windows and in the Mac app."""
    own = os.environ.get("OPENTERMINAL_MT_FOLDER")
    if own:
        return [Path(own)]
    tail = Path("MetaQuotes/Terminal/Common/Files") / BRIDGE
    if sys.platform == "win32":
        return [Path(os.environ.get("APPDATA", "")) / tail]
    roots = [*Path.home().glob("Library/Application Support/net.metaquotes.wine.metatrader*/drive_c/users/*/AppData/Roaming"),
             *Path.home().glob(".wine/drive_c/users/*/AppData/Roaming"), *Path.home().glob(".mt*/drive_c/users/*/AppData/Roaming")]
    return [r / tail for r in roots]


def bridge_files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in bridge_folders():
        for f in d.glob("*.csv"):
            if f.stem not in found or f.stat().st_mtime > found[f.stem].stat().st_mtime:
                found[f.stem] = f
    return found


def metatrader(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    files = bridge_files()
    name = re.sub(r"[/\\:*?| <>]", "_", symbol)
    f = {k.upper(): v for k, v in files.items()}.get(f"{name}_{tf}".upper())
    if f is None:
        seen = ", ".join(sorted(files)[:8])
        raise FeedError(f"MetaTrader sends nothing for {symbol} {tf}: put the Expert Advisor on that chart." + (f" Received now: {seen}" if seen else ""))
    for attempt in range(5):  # the file can be read while MetaTrader writes it
        text = f.read_text("ascii", errors="replace")
        if text.rstrip().endswith("#end"):
            break
        time.sleep(0.05 * (attempt + 1))
    else:
        raise FeedError("the MetaTrader file is incomplete, try again")
    rows = [x.split(",") for x in text.splitlines()[1:] if x and not x.startswith("#")]
    return finish(pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).astype({"timestamp": "int64"}), tf, bars, "MetaTrader", symbol)


# ---------------------------------------------------------------- futures platforms used by prop firms

TOPSTEP = "https://api.topstepx.com"


def _topstep_login() -> dict:
    with client(TOPSTEP) as http:
        d = ask(http, "POST", "/api/Auth/loginKey", "TopstepX", json={"userName": get_key("TOPSTEPX_USER"), "apiKey": get_key("TOPSTEPX_API_KEY")})
    if not d.get("success"):
        why = {3: "wrong username or API key", 7: "agreements to accept on the platform first", 9: "no active API subscription", 10: "API key login turned off by the firm"}
        raise FeedError(f"TopstepX refused the login: {why.get(d.get('errorCode'), d.get('errorMessage') or 'unknown reason')}")
    return {"headers": {"Authorization": f"Bearer {d['token']}"}}


@by_hour
def topstep(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Futures. NQ finds the active contract by itself; a full id such as CON.F.US.ENQ.H27 is accepted too."""
    s = remember("topstep", 80000, _topstep_login)
    unit, n = {"1m": (2, 1), "5m": (2, 5), "15m": (2, 15), "30m": (2, 30), "1h": (3, 1), "4h": (3, 4), "1d": (4, 1)}[tf]
    with client(TOPSTEP, headers=s["headers"]) as http:
        cid = symbol
        if not symbol.startswith("CON."):
            found = ask(http, "POST", "/api/Contract/search", "TopstepX", json={"live": False, "searchText": symbol}).get("contracts") or []
            exact = [c for c in found if re.fullmatch(rf"{re.escape(symbol.upper())}[FGHJKMNQUVXZ]\d{{1,2}}", c["name"].upper()) or c["name"].upper() == symbol.upper()]
            best = next((c for c in exact if c.get("activeContract")), exact[0] if exact else None)
            if best is None:
                raise FeedError(f"TopstepX has no contract named {symbol}")
            cid = best["id"]
        d = ask(http, "POST", "/api/History/retrieveBars", "TopstepX", json={
            "contractId": cid, "live": False, "startTime": f"{span(tf, bars, 0.6):%Y-%m-%dT%H:%M:%SZ}", "endTime": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
            "unit": unit, "unitNumber": n, "limit": min(bars + 1, 20000), "includePartialBar": True})
    if not d.get("success"):
        raise FeedError(f"TopstepX: {d.get('errorMessage') or d.get('errorCode')}")
    return finish([{"timestamp": b["t"], "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"], "volume": b["v"]} for b in d["bars"] or []], tf, bars,
                  "TopstepX", symbol, "futures")


def _tradovate_login() -> dict:
    body = {"name": get_key("TRADOVATE_USER"), "password": get_key("TRADOVATE_PASSWORD"), "appId": "terminal-open-source", "appVersion": "1.0",
            "deviceId": str(uuid.uuid5(uuid.NAMESPACE_DNS, "terminal-open-source")), "cid": int(get_key("TRADOVATE_CID")), "sec": get_key("TRADOVATE_SECRET")}

    def login(env):
        with client(f"https://{env}.tradovateapi.com") as http:
            d = ask(http, "POST", "/v1/auth/accesstokenrequest", "Tradovate", json=body)
        if d.get("p-ticket"):
            raise FeedError(f"Tradovate: too many logins, wait {d.get('p-time', 60)} seconds")
        if d.get("errorText") or not d.get("mdAccessToken"):
            raise FeedError(f"Tradovate refused the login: {str(d.get('errorText') or 'no market data on this account')[:160]}")
        return {"md": d["mdAccessToken"], "token": d["accessToken"], "env": env}
    return first_that_works(("demo", "live"), login)


@by_hour
def tradovate(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Futures, contract with its month: MNQH7. Needs Tradovate's API access and a market data subscription."""
    s = remember("tradovate", 3600, _tradovate_login)
    kind, size = ("DailyBar", 1) if tf == "1d" else ("MinuteBar", TIMEFRAMES[tf] // 60)
    ask_chart = {"symbol": symbol.upper(), "chartDescription": {"underlyingType": kind, "elementSize": size, "elementSizeUnit": "UnderlyingUnits", "withHistogram": False},
                 "timeRange": {"asMuchAsElements": min(bars + 1, 5000)}}
    rows: list = []
    ws = connect_ws("wss://md.tradovateapi.com/v1/websocket")
    try:
        end, step = time.monotonic() + 40, 0
        while time.monotonic() < end:
            m = ws.recv(timeout=20)
            if m == "o":
                ws.send(f"authorize\n1\n\n{s['md']}")
            elif m == "h":
                ws.send("[]")
            elif m.startswith("a"):
                for x in json.loads(m[1:]):
                    if x.get("s") and x["s"] != 200 or (x.get("d") or {}).get("errorText"):
                        raise FeedError(f"Tradovate: {str((x.get('d') or {}).get('errorText') if isinstance(x.get('d'), dict) else x.get('d'))[:160]}")
                    if x.get("i") == 1 and step == 0:
                        step = 1
                        ws.send(f"md/getChart\n2\n\n{json.dumps(ask_chart)}")
                    for c in (x.get("d") or {}).get("charts", []) if x.get("e") == "chart" else []:
                        rows += c.get("bars") or []
                        if c.get("eoh"):
                            return finish([{"timestamp": b["timestamp"], "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                                            "volume": b.get("upVolume", 0) + b.get("downVolume", 0)} for b in rows], tf, bars, "Tradovate", symbol, "futures")
        raise FeedError("Tradovate did not finish sending the prices")
    except TimeoutError:
        raise FeedError("Tradovate stopped answering") from None
    finally:
        ws.close()


def _rithmic_lib():
    try:
        import async_rithmic
    except ImportError:
        raise FeedError("Rithmic needs one more package: pip install 'terminal-open-source[rithmic]'") from None
    return async_rithmic


RITHMIC = "rprotocol.rithmic.com:443"


@by_hour
def rithmic(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Futures, contract:exchange, for example NQH7:CME. The system name is the one of the prop firm."""
    lib = _rithmic_lib()
    name, _, exchange = symbol.upper().partition(":")
    kind, n = (lib.TimeBarType.DAILY_BAR, 1) if tf == "1d" else (lib.TimeBarType.MINUTE_BAR, TIMEFRAMES[tf] // 60)

    async def read():
        c = lib.RithmicClient(user=get_key("RITHMIC_USER"), password=get_key("RITHMIC_PASSWORD"), system_name=get_key("RITHMIC_SYSTEM"), app_name="terminal-open-source",
                              app_version="1.0", url=RITHMIC, reconnection_settings=lib.ReconnectionSettings(max_retries=1, backoff_type="constant", interval=2))
        await c.connect(plants=[lib.SysInfraType.HISTORY_PLANT])
        try:
            return await c.get_historical_time_bars(name, exchange or "CME", span(tf, bars, 0.6), datetime.now(UTC), kind, n)
        finally:
            await c.disconnect()
    if "rithmic" in TOKENS and TOKENS["rithmic"][0] > time.time():
        raise FeedError(TOKENS["rithmic"][1]["refused"])
    try:
        got = asyncio.run(asyncio.wait_for(read(), 90))
    except (FeedError, PermissionError):
        raise
    except Exception as e:
        why = f"Rithmic: {type(e).__name__} {str(e)[:160]}".strip()
        TOKENS["rithmic"] = (time.time() + 120, {"refused": why})
        raise FeedError(why) from None
    return finish(rithmic_rows(got, tf), tf, bars, "Rithmic", symbol)


def rithmic_rows(got: list[dict], tf: str) -> list[dict]:
    """Rithmic stamps a bar with its end; here a bar carries its start. Daily bars are stamped with the date itself (20270115)."""
    out = []
    for b in got:
        m = int(b["marker"])
        t = datetime.strptime(str(m), "%Y%m%d").replace(tzinfo=UTC) if m < 10**8 else datetime.fromtimestamp(m - TIMEFRAMES[tf], UTC)
        out.append({"timestamp": t, "open": b["open_price"], "high": b["high_price"], "low": b["low_price"], "close": b["close_price"], "volume": b.get("volume", 0)})
    return out


def rithmic_systems(url: str = RITHMIC) -> list[str]:
    """Names accepted by a Rithmic gateway. Asked before any login, so it also proves that the gateway answers."""
    lib = _rithmic_lib()

    async def read():
        c = lib.RithmicClient(user="", password="", system_name="", app_name="terminal-open-source", app_version="1.0", url=url)
        plant = c.plants["history"]
        await plant._connect()
        try:
            return list((await plant.get_system_info()).system_name)
        finally:
            await plant._disconnect(trigger_event=False)
    try:
        return asyncio.run(asyncio.wait_for(read(), 25))
    except Exception as e:
        raise FeedError(f"the Rithmic gateway does not answer ({type(e).__name__})") from None


# ---------------------------------------------------------------- Interactive Brokers

@by_hour
def interactive(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Reads from TWS or IB Gateway open on this computer. STK:AAPL, FX:EURUSD, FUT:NQ@CME"""
    try:
        import ib_async as ib
    except ImportError:
        raise FeedError("Interactive Brokers needs one more package: pip install 'terminal-open-source[ib]'") from None
    logging.getLogger("ib_async").setLevel(logging.CRITICAL)
    kind, _, name = symbol.upper().rpartition(":")
    name, _, exchange = name.partition("@")
    contract = {"FX": lambda: ib.Forex(name), "FUT": lambda: ib.ContFuture(name, exchange or "CME")}.get(kind, lambda: ib.Stock(name, "SMART", "USD"))()
    size = {"1m": "1 min", "5m": "5 mins", "15m": "15 mins", "30m": "30 mins", "1h": "1 hour", "4h": "4 hours", "1d": "1 day"}[tf]
    days = max(1, (datetime.now(UTC) - span(tf, bars, 0.6 if kind else 0.2)).days)
    days = min(days, {"1m": 20, "5m": 100, "15m": 250, "30m": 365}.get(tf, 3650))
    length = f"{days} D" if days <= 365 else f"{-(-days // 365)} Y"

    async def read():
        app = ib.IB()
        for port in (7497, 4002, 7496, 4001):
            try:
                await app.connectAsync("127.0.0.1", port, clientId=871, timeout=4, readonly=True)
                break
            except (OSError, TimeoutError):
                continue
        else:
            raise FeedError("TWS or IB Gateway is not open on this computer, or its API is turned off (Settings, API, Enable ActiveX and Socket Clients)")
        try:
            await app.qualifyContractsAsync(contract)
            return await app.reqHistoricalDataAsync(contract, "", length, size, "MIDPOINT" if kind == "FX" else "TRADES", False, 2, timeout=60)
        finally:
            app.disconnect()
    got = asyncio.run(read())
    return finish([{"timestamp": pd.Timestamp(b.date).tz_localize("UTC") if pd.Timestamp(b.date).tzinfo is None else pd.Timestamp(b.date), "open": b.open, "high": b.high,
                    "low": b.low, "close": b.close, "volume": max(0, float(b.volume))} for b in got or []], tf, bars, "Interactive Brokers", symbol)
