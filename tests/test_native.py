"""The Rust core against the Python code it stands in for: same bars, same refusals, on random and on broken files."""
import io
import lzma
import re
import threading
import time
import zipfile
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import connectors, data, feeds, native
from openterminal.api import app

from .test_feeds import quick, web  # noqa: F401

real_sleep = time.sleep
rust = pytest.mark.skipif(native.core is None, reason="the Rust core is not built")


def python(monkeypatch, work, *args):
    """The same call without the library. Returns the result, or the text of the refusal."""
    with monkeypatch.context() as m:
        m.setattr(native, "core", None)
        return outcome(work, *args)


def outcome(work, *args):
    try:
        return work(*args)
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        assert type(a) is type(b) and a == b, (a, b)
    else:
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def walk(n, seed=0, step="1min", start="2021-01-01"):
    r = np.random.default_rng(seed)
    c = np.round(100 * np.exp(np.cumsum(r.normal(0, 1e-3, n))), 5)
    o = np.r_[100, c[:-1]]
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=n, freq=step, tz="UTC").as_unit("ns"), "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01, "close": c,
                         "volume": r.random(n) * 1000})


@rust
@pytest.mark.parametrize("seed", range(8))
def test_normalize(monkeypatch, seed):
    r, d = np.random.default_rng(seed), walk(5000, seed)
    d["high"] -= np.where(r.random(5000) < 0.1, 0.01 * (1 + 1e-9), 0)  # dust
    d = d.iloc[r.integers(0, 5000, 7000)].reset_index(drop=True)  # unsorted, with doubles
    d["close"] = d["close"].where(r.random(7000) > 0.05)
    d["volume"] = d["volume"].where(r.random(7000) > 0.05).replace(d["volume"].iloc[0], np.inf)
    d["timestamp"] = d["timestamp"].where(r.random(7000) > 0.05)
    seen = []
    real = native.normalize
    monkeypatch.setattr(native, "normalize", lambda x: seen.append(real(x)) or seen[-1])
    a = data.normalize(d)
    assert seen[-1] is not None
    same(a, python(monkeypatch, data.normalize, d))
    d.loc[3, ["open", "high", "low", "close"]] = [1.0, 0.5, 0.4, 1.0]
    same(outcome(data.normalize, d), python(monkeypatch, data.normalize, d))
    same(outcome(data.normalize, d.assign(close=np.nan)), python(monkeypatch, data.normalize, d.assign(close=np.nan)))


def text(d, stamp="%Y-%m-%d %H:%M:%S", sep=",", header=True, names=None, end="\n"):
    d = d.assign(timestamp=d["timestamp"].dt.strftime(stamp))
    return d.rename(columns=names or {}).to_csv(index=False, sep=sep, header=header, lineterminator=end).encode()


GOOD = {
    "iso": lambda d: text(d), "minutes": lambda d: text(d, "%Y-%m-%dT%H:%M"), "zone": lambda d: text(d, "%Y-%m-%dT%H:%M:%SZ"), "offset": lambda d: text(d, "%Y-%m-%d %H:%M:%S+00:00"),
    "dots": lambda d: text(d, "%Y.%m.%d %H:%M", ";"), "windows": lambda d: text(d, end="\r\n"), "bom": lambda d: b"\xef\xbb\xbf" + text(d),
    "short names": lambda d: text(d, names={"timestamp": "ts", "open": "O", "volume": "Vol"}),
    "metatrader": lambda d: text(d, "%Y.%m.%d,%H:%M", header=False).replace(b'"', b""),
    "metatrader 5": lambda d: b"<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n" + text(d, "%Y.%m.%d %H:%M:%S", "\t", header=False).replace(b" ", b"\t"),
    "seconds": lambda d: d.assign(timestamp=d["timestamp"].astype("int64") // 10**9).to_csv(index=False).encode(),
    "milliseconds": lambda d: d.assign(timestamp=d["timestamp"].astype("int64") // 10**6).to_csv(index=False).encode(),
    "nanoseconds": lambda d: d.assign(timestamp=d["timestamp"].astype("int64")).to_csv(index=False).encode(),
    "day beside": lambda d: text(d.rename(columns={"timestamp": "time"}).assign(timestamp=d["timestamp"], date=d["timestamp"].dt.strftime("%Y-%m-%d"),
                                                                              time=d["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"))
                                 [["time", "open", "high", "low", "close", "volume", "date", "timestamp"]]).replace(b",timestamp\n", b",other\n"),
    "no volume": lambda d: text(d.drop(columns="volume")), "digits": lambda d: text(d.assign(volume=np.exp(d["close"] / 9))),
}


@rust
@pytest.mark.parametrize("kind", GOOD)
def test_csv_read_by_rust(monkeypatch, kind):
    d = walk(3000, 3).sample(frac=1, random_state=1)
    raw = GOOD[kind](pd.concat([d, d.iloc[:50]]))
    assert native.read_csv(raw) is not None
    same(data.read_csv(raw), python(monkeypatch, data.read_csv, raw))


HEAD = b"time,open,high,low,close,volume\n"
ROW = b"2025-01-01 00:00:00,1,2,0.5,1.5,3\n"
BAD = [b"", b"\n\n", HEAD, HEAD + ROW, HEAD + ROW + ROW[:30], HEAD + ROW + b"\n" + ROW, HEAD + ROW + b"2025-01-01 00:01:00,,2,0.5,1.5,3\n", HEAD + ROW + b"2025-01-01 00:01:00,nan,2,0.5,1.5,\n",
       HEAD + ROW + b"2025-02-30 00:00:00,1,2,0.5,1.5,3\n", HEAD + ROW + b"2025/01/03 00:00,1,2,0.5,1.5,3\n", HEAD + ROW + b"2025-01-03,1,2,0.5,1.5,3\n", HEAD + ROW + b"garbage,1,2,0.5,1.5,3\n",
       HEAD + ROW + b"2025-01-01 00:01:00,1,2,0.5,1.5,3,9\n", HEAD + b'"2025-01-01 00:00:00","1",2,0.5,1.5,3\n', HEAD + ROW.replace(b"0.5", b"-0.5"), HEAD + ROW.replace(b",2,", b",1.2,"),
       HEAD + ROW + b"2025-01-01 00:01:00,1e0,2.,5e-1,1.5E+0,0\n", HEAD + ROW + b"2025-01-01 00:01:00, 1,2,0.5,1.5,3\n", HEAD + ROW + b"2025-01-01 00:01:00,1,2,0.5,1.5,123456789012345678901\n",
       HEAD + ROW + b"2025-01-01 00:01:00,1,inf,0.5,1.5,3\n", HEAD.replace(b"volume", b"open") + ROW, b"a,b\n1,2\n", b"2025.01.01,1,2,0.5,1.5\n2025.01.02,1,2,0.5,1.5\n",
       b"2025.01.01,00:00,1,2,0.5,1.5\n",
       (HEAD + ROW).decode().encode("utf-16"), (HEAD + ROW).replace(b"volume", "volumé".encode()), (HEAD + ROW).replace(b"\n", b"\r"), b"time,open,high,low,close\n5,1,2,0.5,1.5\n7,1,2,0.5,1.5\n",
       b"date,time,open,high,low,close\n2025-01-01,1735689600,1,2,0.5,1.5\n", b"date,time,open,high,low,close\n2025-01-01,09:30,1,2,0.5,1.5\n2025-01-02,9:30,1,2,0.5,1.5\n",
       b"date,open,high,low,close\n20250101,1,2,0.5,1.5\n", b"time;open;high;low;close\n2025-01-01 00:00;1,5;2;0,5;1,5\n", b"\x00\x01\x02", bytes(range(256)) * 4]


@rust
@pytest.mark.parametrize("raw", BAD, ids=range(len(BAD)))
def test_nasty_csv(monkeypatch, raw):
    same(outcome(data.read_csv, raw), python(monkeypatch, data.read_csv, raw))


@rust
def test_random_damage(monkeypatch):
    """One byte changed anywhere in a file: both readers must still agree."""
    r, raw = np.random.default_rng(5), text(walk(30, 2))
    for _ in range(300):
        b = bytearray(raw)
        b[r.integers(len(b))] = r.choice(np.frombuffer(b"0123456789.,-: \n\rexTZ\"\xff", "uint8"))
        same(outcome(data.read_csv, bytes(b)), python(monkeypatch, data.read_csv, bytes(b)))


@rust
def test_quality(monkeypatch):
    d = walk(20_000, 7).drop(index=range(3000, 9000)).reset_index(drop=True)
    d.loc[5, "volume"], d.loc[6, ["open", "high", "low", "close"]] = 0.0, 50.0
    d.loc[9, "high"] = 900.0
    for x in (d, walk(4000, 1, "1h"), walk(4000, 1, "1h")[lambda x: x["timestamp"].dt.dayofweek < 5].reset_index(drop=True), d.head(1), d.head(2), d.assign(volume=0.0)):
        assert data.quality(x) == python(monkeypatch, data.quality, x)


def candle_file(rows, dtype=feeds._BAR):
    return lzma.compress(np.array(rows, dtype).tobytes(), format=lzma.FORMAT_ALONE)


@rust
def test_dukascopy_files(monkeypatch):
    r = np.random.default_rng(1)
    files = [candle_file([(i * 60, *r.integers(1, 2**31 - 1, 4), r.random() * (r.random() > 0.3)) for i in range(1440)]) for _ in range(20)]
    files += [b"", candle_file([]), candle_file([(0, 1, 1, 1, 1, 0)]), candle_file([(0, -5, 1, 1, 1, np.nan), (60, -5, 1, 1, 1, 2)])]
    day = date(2021, 3, 4)
    start = int(datetime(2021, 3, 4, tzinfo=UTC).timestamp())
    for raw, a in zip(files, native.bi5(files, [start] * len(files), 1e5), strict=True):
        b = feeds._duka_bars(raw, day, 1e5)
        assert len(a) == 0 if b is None else a.to_dict("list") == b[a.columns.tolist()].to_dict("list")
    whole = files[0]
    broken = [whole[:-40], whole[:5], b"not a file", lzma.compress(b"x" * 25, format=lzma.FORMAT_ALONE), whole[:200] + b"\xff" * 50 + whole[250:]]
    assert all(x is None for x in native.bi5(broken, [0] * 5, 1e5))


def zipped(body):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("x.csv", body)
    return f.getvalue()


@rust
def test_binance_files():
    r = np.random.default_rng(2)
    rows = "\n".join(f"{1_700_000_000_000_000 + i * 60_000_000},{','.join(repr(float(x)) for x in r.random(5) * 70_000)},{i},9,9" for i in range(2000))
    good = [zipped(rows), zipped("open_time,open,high,low,close,volume,x\n1600000000000,1,2,0.5,1.5,3,0\r\n\n"), zipped("")]
    for raw, a in zip(good, native.zips(good), strict=True):
        b = feeds._archive_rows(raw)
        assert a["timestamp"].tolist() == b["timestamp"].tolist() and all(a[c].tolist() == pd.to_numeric(b[c]).tolist() for c in native.FIELDS)
    damaged = bytearray(good[0])
    damaged[500] ^= 255
    assert all(x is None for x in native.zips([
        b"", b"PK", good[0][:900], bytes(damaged), zipped("1600000000000,1,2\n"), zipped("1600000000000,1,2,0.5,,3\n"), zipped('1600000000000,"1",2,0.5,1,3\n')]))


@rust
def test_the_chart_reads_the_same_numbers(monkeypatch):
    data.save("x", walk(3000, 4).assign(volume=lambda d: d["volume"] * 10.0 ** np.arange(-20, 20).repeat(75)))
    at = TestClient(app)
    fast = at.get("/api/datasets/x")
    assert fast.headers["content-type"] == "application/json" and fast.json() == python(monkeypatch, at.get, "/api/datasets/x").json()


# ---------------------------------------------------------------- downloads, with or without the library

@pytest.fixture(params=[True, False], ids=["rust", "python"])
def core(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(native, "core", None)
    elif native.core is None:
        pytest.skip("the Rust core is not built")


def minutes(r):
    y, m, d = map(int, r.url.path.split("/")[3:6])
    return candle_file([(i * 60, 100 + d, 100 + d, 90, 130 + d, 1) for i in range(0, 1440, 60)])


def test_dukascopy_keeps_the_order_and_what_is_read(web, quick, core):  # noqa: F811
    seen = web(lambda r: httpx.Response(200, content=minutes(r)))
    d = feeds.dukascopy("EURUSD", "1m", 24 * 40)
    assert len(d) == 24 * 40 and d["timestamp"].is_monotonic_increasing and (d["open"] * 1e5).round().astype(int).tolist() == (100 + d["timestamp"].dt.day).tolist()
    before = len(seen)
    same(feeds.dukascopy("EURUSD", "1m", 24 * 40), d)
    assert len(seen) - before <= 2


def test_a_damaged_binance_file_is_never_kept(web, quick, core, tmp_path):  # noqa: F811
    today = datetime.now(UTC).date()

    def month(r):
        if "/monthly/" not in r.url.path:
            return httpx.Response(404)
        t = pd.date_range(r.url.path[-11:-4] + "-01", periods=28 * 24, freq="1h", tz="UTC")
        return httpx.Response(200, content=zipped("\n".join(f"{int(x.timestamp() * 1000)},1,2,0.5,1.5,3,0" for x in t)))
    web(lambda r: httpx.Response(200, content=b"PK broken") if "/monthly/" in r.url.path else httpx.Response(404))
    with pytest.raises(feeds.FeedError, match="abîmé"):
        feeds.binance_archive("BTC/USDT", "1h", 5000)
    assert not list(tmp_path.rglob("*.zip"))
    seen = web(month)
    d = feeds.binance_archive("BTC/USDT", "1h", 5000)
    kept = list(tmp_path.rglob("*.zip"))
    assert len(d) and kept and d["timestamp"].is_monotonic_increasing and d["timestamp"].iloc[-1].date() < today
    seen.clear()
    same(feeds.binance_archive("BTC/USDT", "1h", 5000), d)
    assert not any("/monthly/" in r.url.path and r.url.path[-11:-4] < f"{today - timedelta(days=70):%Y-%m}" for r in seen)


def test_binance_is_never_asked_more_than_eight_files_at_once(web, quick, core):  # noqa: F811
    guard, now, most = threading.Lock(), [0], [0]

    def answer(r):
        with guard:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.005)
        with guard:
            now[0] -= 1
        return httpx.Response(200, content=zipped(f"{int(pd.Timestamp(re.search(r'([0-9]{4}(-[0-9]{2})+).zip', r.url.path)[1], tz='UTC').timestamp() * 1000)},1,2,0.5,1.5,3"))
    monkey, time.sleep = time.sleep, real_sleep
    try:
        web(answer)
        feeds.binance_archive("BTC/USDT", "1h", 50_000)
    finally:
        time.sleep = monkey
    assert 1 < most[0] <= feeds.ARCHIVE_CROWD


# ---------------------------------------------------------------- the whole history of a series

def older(pieces, end=None):
    def read(symbol, tf, before):
        yield from pieces
        if end:
            raise end
    return read


def series(monkeypatch, pieces, end=None):
    whole = walk(6000, 9, "1h", "2024-01-01")
    con = connectors.Connector("fake", "Fake", "", (), "X", lambda *a: whole.tail(200), older=older([whole.iloc[a:b].reset_index(drop=True) for a, b in pieces], end), most=10**6)
    monkeypatch.setitem(connectors.CONNECTORS, "fake", con)
    monkeypatch.setattr(connectors, "_now", lambda: whole["timestamp"].iloc[-1] + pd.Timedelta(hours=1))
    data.save("fake_x", whole.tail(1000).reset_index(drop=True))
    data.set_source("fake_x", "fake", "X", "1h")
    return whole


WINDOWS = [(3000, 5090), (1000, 3090), (0, 1090)]


def test_the_series_is_written_once(monkeypatch, core):
    whole, saved, seen = series(monkeypatch, WINDOWS), [], []
    real = data.save
    monkeypatch.setattr(data, "save", lambda n, d: saved.append(len(d)) or real(n, d))
    r = connectors.lengthen("fake_x", data.source("fake_x"), lambda d: seen.append(len(d)))
    same(data.load("fake_x"), whole)
    assert r["complete"] and saved == [6000] and seen == [3000, 5000, 6000] and not data.aside("fake_x")


class Halt(BaseException):
    pass


@pytest.mark.parametrize("end", [Halt(), ValueError("x"), connectors.SourceLimit("x")], ids=["cancelled", "failed", "limit"])
def test_what_was_read_is_kept_when_it_stops(monkeypatch, end):
    whole = series(monkeypatch, WINDOWS[:2], end)
    try:
        assert not connectors.lengthen("fake_x", data.source("fake_x"))["complete"]
    except (Halt, ValueError) as e:
        assert e is end
    same(data.load("fake_x"), whole.iloc[1000:].reset_index(drop=True))
    assert not data.aside("fake_x")


def test_a_power_cut_loses_nothing(monkeypatch):
    whole = series(monkeypatch, WINDOWS[:2], Halt())
    with monkeypatch.context() as m:
        m.setattr(data, "save", lambda *a: (_ for _ in ()).throw(Halt()))  # the program dies before the series is written
        with pytest.raises(Halt):
            connectors.lengthen("fake_x", data.source("fake_x"))
    assert len(data.load("fake_x")) == 1000 and len(data.aside("fake_x")) == 2 and data.names() == ["fake_x"]
    asked = []

    def rest(symbol, tf, before):
        asked.append(before)
        yield whole.iloc[:1090].reset_index(drop=True)
    monkeypatch.setitem(connectors.CONNECTORS, "fake", connectors.Connector("fake", "Fake", "", (), "X", None, older=rest))
    connectors.lengthen("fake_x", data.source("fake_x"))
    same(data.load("fake_x"), whole)
    assert asked == [whole["timestamp"].iloc[1000] + pd.Timedelta(days=4)] and not data.aside("fake_x")


def test_live_bars_received_meanwhile_stay(monkeypatch):
    whole = series(monkeypatch, WINDOWS)
    extra = walk(3, 1, "1h", "2024-09-07").assign(timestamp=whole["timestamp"].iloc[-1] + pd.to_timedelta([1, 2, 3], unit="h"))

    def live(d):
        data.save("fake_x", pd.concat([whole.tail(1000), extra], ignore_index=True))
    connectors.lengthen("fake_x", data.source("fake_x"), live)
    same(data.load("fake_x"), pd.concat([whole, extra], ignore_index=True))


def old_join(old, new):
    both = old.merge(new, on="timestamp", suffixes=("", "_new"))
    moved = False
    if len(both) >= 2:
        ratio = both["close_new"] / both["close"]
        low, mid, high = ratio.quantile([0.1, 0.5, 0.9])
        if abs(mid - 1) > 0.002 and high - low < 0.001 * mid:
            old, moved = old.assign(**{c: old[c] * mid for c in ("open", "high", "low", "close")}), True
    return data.normalize(pd.concat([new, old], ignore_index=True)), moved


@pytest.mark.parametrize("seed", range(6))
def test_join_gives_what_sorting_everything_gave(seed):
    r, d = np.random.default_rng(seed), walk(3000, seed)
    a, b = (d[r.random(3000) < p].iloc[r.integers(500):-r.integers(1, 500)].reset_index(drop=True) for p in (0.7, 0.4))
    for new in (b, b.assign(**{c: b[c] / 4 for c in ("open", "high", "low", "close")}), d.iloc[:900], d.iloc[2500:], b.sample(frac=1, random_state=1)):
        got, moved = connectors.join(a, new.reset_index(drop=True))
        want, was = old_join(a, new)
        assert moved == was
        pd.testing.assert_frame_equal(got, want, rtol=1e-14)
