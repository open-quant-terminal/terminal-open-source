import os
import stat

import pandas as pd
import pytest

from openterminal import connectors, data, paper
from openterminal.strategy import library


def test_reads_common_csv_shapes():
    mt5 = b"<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n2025.01.02\t10:00:00\t1\t2\t0.5\t1.5\t9\n"
    mt5 += b"2025.01.02\t11:00:00\t1\t2\t0.5\t1.5\t9\n"
    bare = "2025.01.02 10:00,1,2,0.5,1.5,9,3\n2025.01.02 11:00,1,2,0.5,1.5,9,3\n".encode("utf-16")
    plain = b"time;open;high;low;close\n1735812000;1;2;0.5;1.5\n1735815600;1;2;0.5;1.5\n"
    for raw in (mt5, bare, plain):
        df = data.read_csv(raw)
        assert list(df.columns) == data.COLUMNS and len(df) == 2
        assert df["timestamp"][0] == pd.Timestamp("2025-01-02 10:00", tz="UTC")
        assert df["high"][0] == 2


def test_refuses_impossible_bars():
    with pytest.raises(ValueError, match="impossible"):
        data.read_csv(b"time,open,high,low,close\n2025-01-01,1,0.5,0.4,1\n")


def test_quality_sees_gaps(bars):
    assert data.quality(bars)["gaps"] == 0
    assert data.quality(bars.drop(index=range(50, 60)).reset_index(drop=True))["gaps"] == 1


def test_names_cannot_escape_the_folder(bars):
    for bad in ("../x", "a/b", "", ".hidden", "a..b"):
        with pytest.raises(ValueError):
            data.save(bad, bars)
    data.save("ok", bars)
    pd.testing.assert_frame_equal(data.load("ok"), bars)


def test_keys_are_private(monkeypatch):
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    assert not connectors.has_key("LSE_API_KEY")
    connectors.set_key("LSE_API_KEY", "abc")
    assert connectors.get_key("LSE_API_KEY") == "abc"
    if os.name != "nt":  # on Windows the folder of the user is already closed to the others
        assert stat.S_IMODE((data.home() / "keys.json").stat().st_mode) == 0o600
    with pytest.raises(ValueError):
        connectors.set_key("PATH", "x")


def test_forming_bar_is_dropped(bars):
    last = bars["timestamp"].iloc[-1]
    assert len(connectors.closed_only(bars, "1h", last + pd.Timedelta(minutes=30))) == len(bars) - 1
    assert len(connectors.closed_only(bars, "1h", last + pd.Timedelta(hours=1))) == len(bars)


def test_paper_never_trades_before_its_start(bars):
    s = {"id": "x", "spec": library()[0], "connector": "crypto", "symbol": "s", "tf": "1h", "cash": 5000.0,
         "start": bars["timestamp"].iloc[2000].isoformat()}
    r = paper.evaluate(s, bars)
    assert r["trades"] and min(t["entry_time"] for t in r["trades"]) > s["start"]
    early = paper.evaluate(s, bars.iloc[:2500])
    assert early["trades"] == r["trades"][:len(early["trades"])]


def test_weekend_is_not_a_gap(bars):
    week = bars[bars["timestamp"].dt.dayofweek < 5].reset_index(drop=True)
    assert data.quality(week)["gaps"] == 0
    monday = week.index[week["timestamp"].dt.dayofweek == 1][30]
    assert data.quality(week.drop(index=range(monday, monday + 5)).reset_index(drop=True))["gaps"] == 1


def test_view_saved_by_many_at_once(bars):
    from concurrent.futures import ThreadPoolExecutor

    from openterminal.api import View, set_view
    with ThreadPoolExecutor(16) as pool:
        assert all(r == {} for r in pool.map(lambda _: set_view(View(dataset="d", indicators=[])), range(400)))
