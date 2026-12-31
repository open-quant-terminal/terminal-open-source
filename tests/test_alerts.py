"""Alerts, with a mocked network: no real message is ever sent."""
import json
import logging
import os
import stat
import threading
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import alerts, connectors, data, paper, prop
from openterminal.api import app
from openterminal.connectors import demo
from openterminal.strategy import signals
from tests.conftest import make_bars

BOT = "123456789:" + "AbCdEfGhIj" * 3 + "Klmno"
HOOK = "https://discord.com/api/webhooks/" + "1234567890" * 2 + "/" + "zYxWvUtSrQ" * 6
NOW = datetime(2025, 3, 5, 12, 0, 30, tzinfo=UTC)


class Net:
    """The two services, in memory. `say` gives the next answers, 200 by default."""
    def __init__(self):
        self.calls, self.say = [], []

    def __call__(self, request):
        self.calls.append((str(request.url), json.loads(request.content)))
        answer = self.say.pop(0) if self.say else httpx.Response(200, json={"ok": True})
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def net(monkeypatch):
    for k in alerts.SHAPES:
        monkeypatch.delenv(k, raising=False)
    n = Net()
    monkeypatch.setattr(alerts, "_transport", lambda: httpx.MockTransport(n))
    monkeypatch.setattr(alerts, "_last", {})
    monkeypatch.setattr(alerts, "_next", {})
    alerts.errors.clear()
    alerts._events.update(at=None, rows=[])
    return n


def ready(telegram=True, discord=False):
    if telegram:
        alerts.set_channel("telegram", {"TELEGRAM_BOT_TOKEN": BOT, "TELEGRAM_CHAT_ID": "-100123"})
    if discord:
        alerts.set_channel("discord", {"DISCORD_WEBHOOK_URL": HOOK})
    alerts.settings(enabled=True)
    c = alerts.config()
    c["since"] = "2000-01-01T00:00:00+00:00"
    alerts._write("alerts.json", c)


def series(closes, name="crypto_binance-BTC-USDT_1h", end=NOW, tf="1h"):
    """Closed bars, the last one closes at the hour just before `end`."""
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    step = data.TIMEFRAMES[tf]
    last = pd.Timestamp(end).floor(f"{step}s") - pd.Timedelta(seconds=step)
    df = pd.DataFrame({"timestamp": pd.date_range(end=last, periods=len(c), freq=f"{step}s"), "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0})
    data.save(name, df)
    data.set_source(name, "crypto", "binance:BTC/USDT", tf)
    return name


def test_nothing_leaves_when_off_and_secrets_stay_hidden(net, caplog):
    caplog.set_level(logging.DEBUG)
    web = TestClient(app)
    assert web.get("/api/alerts").json()["enabled"] is False
    assert web.post("/api/alerts/settings", json={"enabled": True}).status_code == 400
    r = web.post("/api/alerts/channels/telegram", json={"values": {"TELEGRAM_BOT_TOKEN": BOT, "TELEGRAM_CHAT_ID": "424242"}})
    assert r.status_code == 200
    web.post("/api/alerts/channels/discord", json={"values": {"DISCORD_WEBHOOK_URL": HOOK}})
    name = series([1, 1, 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    alerts.turn(NOW)
    assert net.calls == []
    assert web.post("/api/alerts/test", json={"channel": "telegram"}).json() == {"ok": True, "error": None}
    net.say = [httpx.Response(404, json={"message": HOOK})]
    assert web.post("/api/alerts/test", json={"channel": "discord"}).json()["ok"] is False
    assert web.post("/api/alerts/test", json={"channel": "discord"}).status_code == 400  # five seconds between two tests
    said = web.get("/api/alerts").text + web.get("/api/alerts/history").text + caplog.text + (data.home() / "alerts.json").read_text("utf-8") + (data.home() / "alerts_log.json").read_text("utf-8")
    for secret in (BOT, BOT.split(":")[1], HOOK.split("/")[-1], "424242"):
        assert secret not in said
    assert os.name == "nt" or stat.S_IMODE((data.home() / "keys.json").stat().st_mode) == 0o600
    assert web.post("/api/alerts/channels/telegram", json={"values": {}}).json()["channels"][0]["set"] is False


@pytest.mark.parametrize("url", ["http://discord.com/api/webhooks/1234567890123/" + "a" * 60, "https://evil.example/api/webhooks/1234567890123/" + "a" * 60,
                                 "https://discord.com.evil.example/api/webhooks/1234567890123/" + "a" * 60, "https://discord.com@evil.example/api/webhooks/1234567890123/" + "a" * 60,
                                 "https://discord.com/api/webhooks/1234567890123/" + "a" * 60 + "/../../users", "https://discord.com/api/webhooks/1234567890123/" + "a" * 60 + "?wait=1",
                                 "https://discord.com:8443/api/webhooks/1234567890123/" + "a" * 60, "https://127.0.0.1/api/webhooks/1234567890123/" + "a" * 60])
def test_no_other_address_can_be_reached(net, url):
    with pytest.raises(ValueError, match="webhook Discord"):
        alerts.set_channel("discord", {"DISCORD_WEBHOOK_URL": url})
    connectors.set_key("DISCORD_WEBHOOK_URL", url)  # through the general route, or a file edited by hand
    assert not alerts.send("discord", "x").ok and net.calls == []
    with pytest.raises(ValueError):
        alerts._only(httpx.Request("POST", url if "evil" in url or "127" in url or url.startswith("http:") else "https://evil.example"))


def test_bad_token_is_refused(net):
    for bot, chat in ((BOT + "/x", "1"), ("1:short", "1"), (BOT, "12 34"), (BOT, "")):
        with pytest.raises(ValueError):
            alerts.set_channel("telegram", {"TELEGRAM_BOT_TOKEN": bot, "TELEGRAM_CHAT_ID": chat})
    assert alerts.connected() == []


def test_price_once_per_bar_even_after_a_restart(net):
    ready(discord=True)
    name = series([1, 1, 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2, "way": "up"}, NOW - timedelta(days=1))
    for _ in range(3):
        alerts.turn(NOW)
    assert [u.split("/")[2] for u, _ in net.calls] == ["api.telegram.org", "discord.com"]
    assert "passe au-dessus de 2" in net.calls[0][1]["text"] and net.calls[1][1]["allowed_mentions"] == {"parse": []}
    log = alerts._log()
    log["at"] = {}  # even if the mark is lost, what was said is not said again
    alerts._write("alerts_log.json", log)
    alerts.recover()
    alerts.turn(NOW)
    assert len(net.calls) == 2
    later = NOW + timedelta(hours=2)
    series([1, 1, 3, 1, 3], end=later)  # goes below, then above again: only the way up speaks
    alerts.turn(later)
    assert len(net.calls) == 4


def test_what_happened_before_or_too_long_ago_is_not_sent(net):
    ready()
    name = series([1, 3, 3, 3, 3, 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW)
    alerts.turn(NOW)
    assert alerts.history() == []
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=9))  # the terminal was off when it crossed
    alerts.turn(NOW)
    assert net.calls == [] and alerts.history()[0]["to"]["telegram"]["state"] == "late"


def test_new_bars_are_asked_and_the_forming_one_is_ignored(net, monkeypatch):
    ready()
    name, asked = series([1, 1, 1], end=NOW - timedelta(hours=1)), []

    def fetch(symbol, tf, bars):
        asked.append(symbol)
        rows = make_bars([[1, 9, 1, 9], [9, 9, 1, 1]])
        rows["timestamp"] = [pd.Timestamp("2025-03-05 11:00", tz="UTC"), pd.Timestamp("2025-03-05 12:00", tz="UTC")]
        from openterminal.common import closed_only
        return closed_only(rows, tf, NOW)
    monkeypatch.setitem(connectors.CONNECTORS, "crypto", connectors.Connector("crypto", "c", "", (), "", fetch, every=3))
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    alerts.turn(NOW)
    alerts.turn(NOW)
    assert asked == ["binance:BTC/USDT"] and len(net.calls) == 1 and "Clôture à 9" in net.calls[0][1]["text"]
    assert len(data.load(name)) == 4


def test_an_imported_file_or_a_billed_source_is_refused(net):
    data.save("csv_x", make_bars([[1, 1, 1, 1]] * 5))
    with pytest.raises(ValueError, match="en direct"):
        alerts.add({"kind": "price", "dataset": "csv_x", "level": 2})
    data.set_source("csv_x", "databento", "NQ.v.0", "1h")
    with pytest.raises(ValueError, match="en direct"):
        alerts.add({"kind": "price", "dataset": "csv_x", "level": 2})


def test_indicator_speaks_when_it_becomes_true(net):
    ready()
    name = series([5] * 30 + [6, 7, 8])
    cond = [{"a": "close", "op": ">", "b": {"ind": "SMA", "p": {"timeperiod": 20}}}]
    alerts.add({"kind": "indicator", "name": "Prix {au-dessus}", "dataset": name, "conds": cond}, NOW - timedelta(minutes=70))
    alerts.turn(NOW)
    assert net.calls == []  # true since three bars, it did not become true on the new one
    late = NOW + timedelta(hours=2)
    series([5] * 30 + [6, 7, 8, 1, 9], end=late)
    alerts.turn(late)
    assert len(net.calls) == 1 and "Prix {au-dessus}" in net.calls[0][1]["text"]


def test_retry_waits_longer_and_429_is_obeyed(net):
    ready()
    name = series([1, 1, 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    net.say = [httpx.ConnectError("secret " + BOT), httpx.Response(429, json={"parameters": {"retry_after": 100}}), httpx.ReadTimeout("x"), httpx.Response(200)]
    at, seen = NOW, []
    for _ in range(200):
        n = len(net.calls)
        alerts.turn(at)
        if len(net.calls) > n:
            seen.append((at - NOW).total_seconds())
        at += timedelta(seconds=5)
    assert seen == [0, 15, 115, 295]  # 15 s, then what Telegram asked, then 180 s
    assert "Renvoi" in net.calls[3][1]["text"] and "Renvoi" not in net.calls[1][1]["text"]
    m = alerts.history()[0]["to"]["telegram"]
    assert m["state"] == "sent" and m["tries"] == 4 and BOT not in (data.home() / "alerts_log.json").read_text("utf-8")


def test_a_refused_token_is_not_tried_again_and_old_news_dies(net):
    ready()
    name = series([1, 1, 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    net.say = [httpx.Response(401, json={})]
    for k in range(5):
        alerts.turn(NOW + timedelta(minutes=k))
    assert len(net.calls) == 1 and "refuse ce jeton" in alerts.history()[0]["to"]["telegram"]["error"]
    alerts.add({"kind": "price", "dataset": name, "level": 2.5}, NOW - timedelta(days=1))
    net.say = [httpx.ConnectError("x")] * 50
    for k in range(80):
        alerts.turn(NOW + timedelta(minutes=k))
    m = alerts.history()[0]["to"]["telegram"]
    assert m["state"] == "failed" and len(net.calls) <= 1 + 1 + len(alerts.WAITS)


def test_stop_during_a_send_never_sends_twice(net, monkeypatch):
    ready()
    alerts.add({"kind": "price", "dataset": series([1, 1, 3]), "level": 2}, NOW - timedelta(days=1))

    def dies(*a):
        raise KeyboardInterrupt
    real = alerts.send
    monkeypatch.setattr(alerts, "send", dies)
    with pytest.raises(KeyboardInterrupt):
        alerts.turn(NOW)
    monkeypatch.setattr(alerts, "send", real)
    alerts.recover()
    alerts.turn(NOW)
    assert net.calls == [] and alerts.history()[0]["to"]["telegram"]["state"] == "unknown"


def test_quiet_hours_hold_then_group(net):
    ready()
    alerts.settings(quiet={"on": True, "start": "22:00", "end": "07:00", "tz": "UTC"})
    night = datetime(2025, 3, 5, 23, 0, 5, tzinfo=UTC)
    name = series([1, 1, 3], end=night)
    a = alerts.add({"kind": "price", "dataset": name, "level": 2}, night - timedelta(days=1))
    alerts.add({"kind": "price", "dataset": name, "level": 2.5}, night - timedelta(days=1))
    alerts.turn(night)
    assert net.calls == [] and alerts.overview()["waiting"] == 2
    alerts.change(a["id"], on=False)
    morning = datetime(2025, 3, 6, 7, 0, 5, tzinfo=UTC)
    alerts.turn(morning)
    assert len(net.calls) == 1 and net.calls[0][1]["text"].startswith("Pendant les heures de silence") and net.calls[0][1]["text"].count("au-dessus") == 2
    alerts.add({"kind": "price", "dataset": name, "level": 2.7, "urgent": True}, night - timedelta(days=1))
    alerts.turn(night + timedelta(seconds=20))
    assert len(net.calls) == 2
    assert alerts.quiet({"on": True, "start": "09:00", "end": "10:00", "tz": "Europe/Paris"}, datetime(2025, 7, 1, 7, 30, tzinfo=UTC))
    assert not alerts.quiet({"on": True, "start": "09:00", "end": "10:00", "tz": "Europe/Paris"}, datetime(2025, 7, 1, 9, 30, tzinfo=UTC))


def session(bars, spec, back=400, sid="s1"):
    data.save(f"paper-{sid}", bars)
    s = {"id": sid, "spec": spec, "connector": "crypto", "symbol": "binance:BTC/USDT", "tf": "1h", "cash": 10_000.0, "start": bars["timestamp"].iloc[-back].isoformat()}
    paper._write({**paper.sessions(), sid: s})
    return s


CROSS = {"name": "Croisement", "family": "t", "long": [{"a": {"ind": "EMA", "p": {"timeperiod": 5}}, "op": ">", "b": {"ind": "EMA", "p": {"timeperiod": 20}}}],
         "short": [{"a": {"ind": "EMA", "p": {"timeperiod": 5}}, "op": "<", "b": {"ind": "EMA", "p": {"timeperiod": 20}}}], "sl_atr": 2, "tp_atr": 3, "atr": 14}


def test_paper_bar_by_bar_tells_every_trade_once(net):
    """Bars arrive one at a time. What was told must be the trades of the engine at the end, no more, no less."""
    ready()
    bars = demo("TEST", "1h", 700)
    n = 500
    start = bars["timestamp"].iloc[n].to_pydatetime()
    s = session(bars.iloc[:n], CROSS, 1)
    for kind in ("signal", "position"):
        alerts.add({"kind": kind, "session": "*"}, start)
    for i in range(n + 1, len(bars) + 1):
        data.save("paper-s1", bars.iloc[:i])
        alerts.turn(bars["timestamp"].iloc[i - 1].to_pydatetime() + timedelta(hours=1, seconds=20))
    v = paper.evaluate(s, bars)
    text = "\n".join(b["text"] for _, b in net.calls)
    first = start.isoformat()
    assert len(v["trades"]) > 5
    assert text.count("Position ouverte") == sum(t["entry_time"] >= first for t in v["trades"]) + bool(v["open"])
    assert text.count("Position fermée") == sum(t["exit_time"] >= first for t in v["trades"])
    target = signals(CROSS, alerts.Cache(bars))[0]
    assert text.count("Signal ") == int((abs(target[n:]) == 2).sum())
    assert all(s["state"] == "sent" for m in alerts.history(500) for s in m["to"].values())


def test_prop_limit_by_hand(net):
    days = pd.date_range("2025-01-01", periods=6, freq="12h", tz="UTC").to_series(index=range(6))
    eq = np.array([100, 104, 103, 101, 98, 95.0])
    r = alerts.Result(days, eq, eq - 1, np.zeros(6), np.empty((0, 8)), {}, eq + 1)
    total, daily, _ = alerts.used(r, 0, prop.Rules(targets=(), max_loss=0.10, daily_loss=0.05))
    assert np.allclose(total, [0.1, -0.3, -0.2, 0, 0.3, 0.6])
    assert np.allclose(daily, [0.2, -0.6, 0.4, 0.8, 0.8, 1.4])  # days start at 100, 104 and 101
    total, _, _ = alerts.used(r, 0, prop.Rules(targets=(), max_loss=0.10, drawdown="trailing_eod"))
    assert np.allclose(total, [0.1, -0.3, 0.2, 0.4, 0.7, 1.0])  # best close of a finished day: 100, 104, 104
    total, _, _ = alerts.used(r, 0, prop.Rules(targets=(), max_loss=0.10, drawdown="trailing_intraday", lock=0.0))
    assert np.isclose(total[-1], 1 - (0.94 - 0.95) / 0.10)  # the best point is 105


def test_prop_alert_and_account_is_the_paper_one(net):
    ready()
    bars = demo("TEST", "1h", 900)
    end = bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(hours=1, seconds=5)
    s = session(bars, CROSS)
    res, first = alerts._account(s, bars)
    assert np.allclose(res.equity[first:], paper.evaluate(s, bars)["curve"])
    alerts.add({"kind": "prop", "session": "s1", "rules": {"max_loss": 0.001, "daily_loss": 0.0005, "targets": []}, "share": 0.5}, end - timedelta(hours=3))
    alerts.turn(end)
    alerts.turn(end)
    assert len(net.calls) == 1 and "Limite de perte" in net.calls[0][1]["text"]


def test_silence_knows_the_hours_of_the_market(net):
    ready()
    ts = pd.date_range("2025-01-06", "2025-03-07 20:59", freq="1h", tz="UTC")
    ts = ts[(ts.day_of_week < 5) & (ts.hour >= 14) & (ts.hour < 21)]  # open 7 hours a day, closed at the weekend
    shut = pd.Series(ts)
    assert alerts.missing(shut, 3600, datetime(2025, 3, 9, 12, tzinfo=UTC)) == 0  # Sunday
    assert alerts.missing(shut, 3600, datetime(2025, 3, 10, 18, 5, tzinfo=UTC)) == 4  # Monday, bars of 14 to 17 h
    round_the_clock = pd.Series(pd.date_range("2025-01-06", "2025-03-07 20:59", freq="1h", tz="UTC"))
    assert alerts.missing(round_the_clock, 3600, datetime(2025, 3, 8, 1, 0, tzinfo=UTC)) == 4
    s = session(demo("TEST", "1h", 900), CROSS)
    last = data.load("paper-s1")["timestamp"].iloc[-1].to_pydatetime()
    alerts.add({"kind": "silent", "session": s["id"], "bars": 5}, last)
    for h in (2, 5, 6.1, 7, 9):
        alerts.turn(last + timedelta(hours=h))
    assert len(net.calls) == 1 and "5 barres manquent" in net.calls[0][1]["text"]


def test_macro_once_before_the_hour(net, monkeypatch):
    ready()
    soon = (NOW + timedelta(minutes=30)).isoformat()
    rows = [{"time": soon, "title": "Consumer Price Index", "high": True}, {"time": soon, "title": "Small one", "high": False},
            {"time": (NOW + timedelta(minutes=5)).isoformat(), "title": "A day without hour", "high": True, "all_day": True}]
    monkeypatch.setattr(alerts.macro, "calendar", lambda *a: {"events": rows})
    alerts.add({"kind": "macro", "minutes": 15}, NOW)
    for m in range(0, 40, 2):
        alerts.turn(NOW + timedelta(minutes=m))
    assert len(net.calls) == 1 and net.calls[0][1]["text"] == "Annonce dans 14 min : Consumer Price Index"


def test_one_broken_rule_does_not_stop_the_others(net, monkeypatch):
    ready()
    name = series([1, 1, 3])
    r = alerts.add({"kind": "macro"}, NOW)
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    monkeypatch.setattr(alerts, "_calendar", lambda now: 1 / 0)
    alerts.turn(NOW)
    assert len(net.calls) == 1 and alerts.errors[r["id"]] == "ZeroDivisionError"


def test_loop_stops_with_the_server_and_is_light(net):
    import time
    ready()
    name = series(np.r_[np.ones(3000), 3])
    alerts.add({"kind": "price", "dataset": name, "level": 2}, NOW - timedelta(days=1))
    alerts.turn(NOW)
    t = time.perf_counter()
    for _ in range(50):
        alerts.turn(NOW)
    assert (time.perf_counter() - t) / 50 < 0.02  # nothing new: under 20 ms a turn
    stop = threading.Event()
    th = threading.Thread(target=alerts.follow, args=(stop, 0.02), daemon=True)
    th.start()
    stop.set()
    th.join(2)
    assert not th.is_alive()


def test_the_server_starts_and_stops_the_loop(net, monkeypatch):
    import uvicorn

    from openterminal import api
    seen, real = [], alerts.follow
    monkeypatch.setattr(alerts, "follow", lambda stop: real(stop, 0.02))

    def runs(self):
        seen.extend(t for t in threading.enumerate() if t.name == "alerts")
    monkeypatch.setattr(uvicorn.Server, "run", runs)
    monkeypatch.setattr(api, "_answers", lambda url: False)  # a terminal open on this computer must not change the test
    monkeypatch.setattr("sys.argv", ["openterminal", "--no-browser", "--no-download"])
    api.main()
    assert len(seen) == 1
    seen[0].join(2)
    assert not seen[0].is_alive()


def test_it_cannot_place_an_order():
    text = open(alerts.__file__, encoding="utf-8").read()
    assert "broker" not in text.replace("import", "") and not hasattr(alerts, "broker")


def test_rules_are_checked(net):
    web = TestClient(app)
    name = series([1, 1, 3])
    for bad in ({}, {"kind": "price", "dataset": "none", "level": 1}, {"kind": "price", "dataset": name, "level": "a"}, {"kind": "price", "dataset": name, "level": 2, "way": "x"},
                {"kind": "indicator", "dataset": name, "conds": []}, {"kind": "signal", "session": "none"}, {"kind": "macro", "minutes": 0}, {"kind": "prop", "session": "*"}):
        assert web.post("/api/alerts/rules", json={"rule": bad}).status_code == 400, bad
    r = web.post("/api/alerts/rules", json={"rule": {"kind": "price", "dataset": name, "level": 2}}).json()
    assert web.post(f"/api/alerts/rules/{r['id']}/switch", json={"on": False}).json()["rules"][0]["on"] is False
    assert web.post(f"/api/alerts/rules/{r['id']}/remove").json()["rules"] == []
    assert web.post("/api/alerts/rules/none/remove").status_code == 404


def test_a_strong_move_is_told_once_until_it_ends_or_turns_over(net):
    ready()
    name = series([100, 100, 100, 104, 105, 101, 100, 95, 96])
    alerts.add({"kind": "move", "dataset": name, "share": 0.03, "bars": 2}, NOW - timedelta(days=1))
    alerts.turn(NOW)
    texts = [m["text"] for m in alerts.history()][::-1]
    assert len(texts) == 2
    assert "prend 4.0% en 2 bougies" in texts[0] and "perd 4.8% en 2 bougies" in texts[1]  # 100 after 105
    alerts.turn(NOW)
    assert len(alerts.history()) == 2


@pytest.mark.parametrize("bad", [{"share": 0}, {"share": 2}, {"bars": 0}, {"bars": 9999}, {"share": "x"}])
def test_a_move_needs_a_possible_size(net, bad):
    with pytest.raises(ValueError):
        alerts.add({"kind": "move", "dataset": series([1, 1, 1]), "share": 0.03, "bars": 2, **bad})


def test_a_one_time_alert_switches_itself_off_after_its_message(net):
    ready()
    name = series([1, 3, 1, 1, 1, 3])
    r = alerts.add({"kind": "price", "dataset": name, "level": 2, "once": True}, NOW - timedelta(days=1))
    alerts.turn(NOW)
    assert len(net.calls) == 1  # the older crossings are in the history, never sent
    assert next(x for x in alerts.config()["rules"] if x["id"] == r["id"])["on"] is False
    later = NOW + timedelta(hours=2)
    series([1, 1, 1, 3, 1, 3], end=later)
    alerts.turn(later)
    assert len(net.calls) == 1
