import json
import time

import pytest
from fastapi.testclient import TestClient

from openterminal import data
from openterminal.api import app
from openterminal.strategy import library


@pytest.fixture
def web(bars):
    data.save("d", bars)
    return TestClient(app)


def wait(web, r):
    assert r.status_code == 200, r.text
    for _ in range(600):
        j = web.get(f"/api/jobs/{r.json()['id']}").json()
        if j["state"] in ("done", "failed"):
            assert j["state"] == "done", j
            return j["result"]
        time.sleep(0.05)
    raise AssertionError("job too long")


def test_refuses_other_sites(web):
    assert web.get("/api/status", headers={"origin": "https://evil.example"}).status_code == 403
    assert web.get("/api/status", headers={"host": "evil.example"}).status_code == 403
    assert web.get("/api/status", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert web.get("/api/status", headers={"origin": "http://localhost:5173"}).status_code == 403


def test_keys_are_never_returned(web, monkeypatch):
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    assert web.post("/api/datasets/fetch", json={"connector": "lse", "symbol": "a:b", "tf": "1h"}).status_code == 401
    web.post("/api/keys", json={"name": "LSE_API_KEY", "value": "very-private"})
    body = web.get("/api/connectors").text
    assert "very-private" not in body and '"ready":true' in body


def test_data_and_backtest(web):
    spec = library()[0]
    assert web.get("/api/datasets/d").json()["quality"]["bars"] == 3000
    r = web.post("/api/backtest", json={"dataset": "d", "spec": spec}).json()
    assert r["metrics"]["trades"] == r["trades_total"] > 0
    v = web.post("/api/indicators/compute", json={"dataset": "d", "name": "SMA", "params": {"timeperiod": 20}}).json()["outputs"]["real"]
    assert v[0] is None and v[-1] > 0


def test_errors_are_readable(web):
    assert web.get("/api/datasets/none").status_code == 404
    assert web.get("/api/nothing").status_code == 404
    r = web.post("/api/backtest", json={"dataset": "d", "spec": {"long": [{"a": "x", "op": ">", "b": 1}]}})
    assert r.status_code == 400 and "unknown price" in r.json()["detail"]
    r = web.post("/api/backtest", json={"dataset": "d", "spec": {"long": [{"op": ">"}]}})
    assert r.status_code == 400


def test_files_outside_the_interface_are_not_served(web):
    r = web.get("/..%2f..%2fpyproject.toml")
    assert "setuptools" not in r.text


def test_jobs(web):
    r = wait(web, web.post("/api/jobs/screen", json={"dataset": "d", "count": 50}))
    assert r["tested"] == 50
    spec = library()[0]
    assert wait(web, web.post("/api/jobs/optimize", json={"dataset": "d", "spec": spec, "budget": 20, "min_trades": 5}))["evaluations"] == 20
    assert len(wait(web, web.post("/api/jobs/compare", json={"dataset": "d", "spec": spec, "budget": 15, "min_trades": 5}))["rows"]) == 13


def test_challenge(web):
    r = web.post("/api/challenge", json={"dataset": "d", "spec": library()[200]}).json()
    assert r["pass"] + r["daily_loss"] + r["total_loss"] + r["timeout"] == pytest.approx(1)


def test_assistant_sees_the_screen(web):
    from openterminal import mcp_server as m
    web.post("/api/view", json={"dataset": "d", "indicators": [{"name": "RSI", "params": {"timeperiod": 14}}], "strategy": library()[0]})
    v = m.current_view()
    assert len(v["indicators"][0]["last_values"]["real"]) == 5 and "sharpe" in v["result"]
    json.dumps(v)
    assert len(m.get_bars("d", 9999)) == 500


def test_an_imported_or_unknown_file_has_no_source(web):
    r = web.get("/api/datasets/nothing_NOPE_1h/source")
    assert r.status_code == 200 and r.json() is None


def test_saved_strategies_keep_name_note_and_measure(web, bars):
    spec = library()[20]
    a = web.post("/api/saved", json={"spec": spec, "name": " Ma stratégie ", "note": "à surveiller"}).json()
    assert a["name"] == "Ma stratégie"
    b = web.post("/api/saved", json={"spec": {**spec, "sl_atr": 3.5}, "name": "Ma stratégie", "replace": a["id"]}).json()
    rows = web.get("/api/saved").json()
    assert [r["spec"]["id"] for r in rows] == [b["id"]] != [a["id"]] and rows[0]["note"] == "à surveiller" and rows[0]["saved"]
    assert web.post("/api/saved", json={"spec": spec, "name": "  "}).status_code == 400
    wait(web, web.post("/api/jobs/measure", json={"dataset": "d", "ids": [b["id"]], "unseen": 0.3}))
    m = web.get("/api/saved").json()[0]["measure"]
    assert m["trades"] > 0 and m["curve"][0] == 1 and m["end"] < str(bars["timestamp"].iloc[2150])
    web.post(f"/api/mine/{b['id']}/remove")
    assert web.get("/api/saved").json() == []


def test_the_page_can_tell_that_the_terminal_was_updated(web):
    assert web.get("/api/status").json()["build"] == web.get("/api/status").json()["build"] != ""
