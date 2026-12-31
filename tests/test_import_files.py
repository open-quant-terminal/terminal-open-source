"""Price files as people have them: French, American, spreadsheets, platforms. And series that grow without holes or false crashes."""
import numpy as np
import pandas as pd
import pytest

from openterminal import connectors, data, library
from tests.test_library import web  # noqa: F401

DAYS, HOURS = pd.bdate_range("2026-01-02", periods=20), pd.date_range("2026-01-02", periods=30, freq="h")
PRICES = (100.5, 101.25, 99.5, 100.75)


def text(fmt, title="Date,Open,High,Low,Close,Volume", sep=",", mark=".", when=DAYS):
    rows = [sep.join([d.strftime(fmt), *(str(p).replace(".", mark) for p in PRICES), "1000"]) for d in when]
    return "\n".join([title.replace(",", sep), *rows] if title else rows).encode()


def same(raw, when=DAYS):
    df = data.read_csv(raw)
    assert df["timestamp"].dt.tz_localize(None).tolist() == list(when)
    assert (df[["open", "high", "low", "close"]] == PRICES).all().all()
    return df


@pytest.mark.parametrize("fmt", ["%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%Y%m%d", "%Y.%m.%d", "%Y/%m/%d", "%Y-%m-%d", "%d %b %Y"])
def test_dates(fmt):
    same(text(fmt))
    same(text(fmt, when=DAYS[::-1])[:], DAYS)


@pytest.mark.parametrize("fmt", ["%d/%m/%Y", "%m/%d/%Y"])
def test_a_few_days_that_could_be_months(fmt):
    few = pd.date_range("2026-03-02", periods=5)
    same(text(fmt, when=few), few)
    with pytest.raises(ValueError, match="jour/mois"):
        data.read_csv(text(fmt, when=few[:1]))


def test_french_spreadsheet():
    for coding in ("utf-8", "latin-1"):
        same(text("%d/%m/%Y", "Date,Ouverture,Haut,Bas,Clôture,Volume", ";", ",").decode().encode(coding))


@pytest.mark.parametrize("raw", [text("%d/%m/%Y,%H:%M", "", when=HOURS), text("%Y%m%d %H%M%S", "", ";", when=HOURS), text("%Y.%m.%d,%H:%M", "", when=HOURS),
                                 text("%Y%m%d,%H%M%S", "Date,Time,Open,High,Low,Close,Volume", when=HOURS), text("%d.%m.%Y %H:%M:%S.000", "Gmt time,Open,High,Low,Close,Volume", when=HOURS)])
def test_platforms(raw):
    same(raw, HOURS)


def test_metatrader_5():
    raw = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n" + "\n".join(f"{d:%Y.%m.%d}\t{d:%H:%M:%S}\t100.5\t101.25\t99.5\t100.75\t512\t0\t3" for d in HOURS)
    assert (same(raw.encode(), HOURS)["volume"] == 512).all()


def test_thousands():
    raw = '"Date","Price","Open","High","Low","Vol.","Change %"\n' + "\n".join(f'"{d:%m/%d/%Y}","25,100.75","25,000.50","25,200.25","24,900.50","1.25M","-0.35%"' for d in DAYS)
    fr = '"Date","Dernier","Ouv."," Plus Haut","Plus Bas","Vol.","Variation %"\n' + "\n".join(f'"{d:%d/%m/%Y}","25.100,75","25.000,50","25.200,25","24.900,50","1,25M","-0,35%"' for d in DAYS)
    for x in (raw, fr):
        df = data.read_csv(x.encode())
        assert df.iloc[0, 1:].tolist() == [25000.5, 25200.25, 24900.5, 25100.75, 1_250_000] and len(df) == 20


def test_unreadable_dates_are_said():
    with pytest.raises(ValueError, match="hello"):
        data.read_csv(text("%d/%m/%Y") + b"\nhello,1,2,0.5,1,1\n")
    assert len(data.read_csv(text("%Y-%m-%d") + b"\n2026-03-05,,,,,\n")) == 20


def bars(n, scale=1.0, start="2026-01-01"):
    c = 100 + np.arange(n) * .01
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=n, freq="1h", tz="UTC"), **{k: c * scale for k in ("open", "high", "low", "close")}, "volume": 1.0})


def test_a_split_is_not_a_crash():
    old, new = bars(200), bars(300, .1).iloc[150:].reset_index(drop=True)
    for out in (data.follow(old, new), connectors.join(old, new)[0], data.load(data.merge(data.save("yahoo_X_1h", old), new))):
        assert len(out) == 300 and out["close"].pct_change().abs().max() < .001 and out["close"].iloc[0] == pytest.approx(10)


def test_a_hole_is_refused():
    with pytest.raises(ValueError, match="manque"):
        data.follow(bars(200), bars(300).iloc[210:].reset_index(drop=True))
    assert data.follow(bars(200), bars(150)).equals(bars(200))


def test_live_fills_the_hole_or_says_it(web, monkeypatch):  # noqa: F811
    from dataclasses import replace
    end = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=1)
    whole = bars(9000).assign(timestamp=pd.date_range(end=end, periods=9000, freq="1min"))
    name = data.save(data.safe_name("crypto", "binance:BTC/USDT", "1m"), whole.iloc[:2000].reset_index(drop=True))
    data.set_source(name, "crypto", "binance:BTC/USDT", "1m")
    con = connectors.CONNECTORS["crypto"]
    for most, whole_again in ((5000, False), (20_000, True)):
        monkeypatch.setitem(connectors.CONNECTORS, "crypto", replace(con, fetch=lambda s, tf, n, most=most: whole.tail(min(n, most)).reset_index(drop=True)))
        r = web.get(f"/api/datasets/{name}/live")
        step = data.load(name)["timestamp"].diff().dropna()
        assert (step == pd.Timedelta(minutes=1)).all() and (r.status_code == 200) == whole_again
    assert len(data.load(name)) == 9000


def test_what_was_said_about_a_file_survives_a_download(web):  # noqa: F811
    send = lambda: web.post("/api/datasets/upload", files={"file": ("mine.csv", text("%Y-%m-%d %H:%M", when=HOURS))}).json()["name"]  # noqa: E731
    name = send()
    library.declare(name, "future", "America/New_York")
    first = data.load(name)["timestamp"].iloc[0]
    library.gathering("on")
    assert library.nature(name)["instrument"] == "future" and library.gathering() == "on"
    with pytest.raises(ValueError, match="déjà"):
        library.declare(name, zone="America/New_York")
    send()  # the same file again: nothing is known about it any more, its clock can be set
    assert library.nature(name)["instrument"] == "unknown"
    library.declare(name, zone="America/New_York")
    assert data.load(name)["timestamp"].iloc[0] == first
