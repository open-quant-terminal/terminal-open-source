"""The part kept unseen stays unseen: two markets that differ only there give the same answers on every screen."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import data
from openterminal.api import app
from openterminal.indicators import Cache
from openterminal.strategy import library, run

UNSEEN = 0.3


@pytest.fixture
def web(bars):
    """`a` and `b` are the same market until the seal; `b` then goes its own way."""
    k = len(bars) - int(len(bars) * UNSEEN)
    other = bars.copy()
    path = np.exp(np.random.default_rng(9).normal(0.002, 0.02, len(bars) - k).cumsum())
    for c in ("open", "high", "low", "close"):
        other.loc[other.index[k:], c] = bars[c].iloc[k:].to_numpy() * path
    data.save("a", bars)
    data.save("b", other)
    return TestClient(app)


@pytest.fixture(scope="module")
def spec(bars):
    return next(s for s in library() if 60 < len(run(s, Cache(bars)).trades) < 400)


def finished(web, r):
    assert r.status_code == 200, r.text
    while (j := web.get(f"/api/jobs/{r.json()['id']}").json())["state"] in ("waiting", "running"):
        pass
    assert j["state"] == "done", j
    return j["result"]


def close(a, b):
    """Equal up to the last digits, which depend on where the processor finds the numbers in memory."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(close, a, b))
    return a == pytest.approx(b, rel=1e-12, abs=1e-14) if isinstance(a, float) else a == b


def strip(x):
    """Leaves out what names the prices themselves."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("data", "suits", "said")}
    return [strip(v) for v in x] if isinstance(x, list) else x


@pytest.mark.parametrize("url", ["backtest", "report", "trades", "analysis", "montecarlo", "regimes", "sizing", "introspect", "challenge",
                                 "jobs/robust", "jobs/firms", "jobs/compare", "jobs/walkforward"])
def test_no_screen_reads_the_sealed_part(web, spec, url):
    more = {"budget": 12, "min_trades": 5, "folds": 2} if url in ("jobs/compare", "jobs/walkforward") else {}
    got = []
    for name in ("a", "b"):
        r = web.post(f"/api/{url}", json={"dataset": name, "spec": spec, "unseen": UNSEEN, **more})
        got.append(strip(finished(web, r) if url.startswith("jobs/") else r.json()))
        assert r.status_code == 200, r.text
    assert got[0] == got[1]


@pytest.mark.parametrize("url", ["backtest", "analysis", "regimes", "introspect"])
def test_it_opens_when_asked(web, spec, url):
    a, b = (web.post(f"/api/{url}", json={"dataset": n, "spec": spec, "unseen": UNSEEN, "reveal": True}).json() for n in ("a", "b"))
    assert a != b


def test_regimes_count_the_trades_of_the_backtest(web, spec):
    q = {"dataset": "a", "spec": spec, "unseen": UNSEEN}
    r = web.post("/api/regimes", json=q).json()
    assert sum(x["trades"] for x in r["rows"]) + r["unknown"] == web.post("/api/report", json=q).json()["trades_total"]


def test_challenge_opens_on_request(web, spec):
    q = {"dataset": "a", "spec": spec, "unseen": UNSEEN}
    shut, seen = web.post("/api/challenge", json={**q, "part": "unseen"}).json(), web.post("/api/challenge", json={**q, "part": "unseen", "reveal": True}).json()
    assert shut["part"] == "past" and not shut["opened"] and set(shut["by_part"]) == {"past"}
    assert seen["part"] == "unseen" and seen["by_part"]["past"] == shut["by_part"]["past"]
    assert seen["by_part"]["past"]["days"] + seen["by_part"]["unseen"]["days"] == seen["by_part"]["all"]["days"]


def test_portfolio_keeps_its_end_closed(web):
    items = [s for s in library()[:40:8]][:3]
    q = {"unseen": UNSEEN, "method": "risk_parity"}
    a, b = (web.post("/api/portfolio", json={**q, "items": [{"dataset": n, "spec": s} for s in items]}).json() for n in ("a", "b"))
    assert a["test"] is None and all(x["test"] is None for x in a["items"]) and len(a["curve"]) == a["split"] < a["days"]
    assert close(strip(a), strip(b))
    seen = web.post("/api/portfolio", json={**q, "reveal": True, "items": [{"dataset": "a", "spec": s} for s in items]}).json()
    assert seen["test"] and len(seen["curve"]) == seen["days"] and close(seen["train"], a["train"])


def test_seasonality_finds_on_the_past_and_checks_after(web):
    a, b = (web.post("/api/seasonality", json={"dataset": n, "unseen": UNSEEN}).json() for n in ("a", "b"))
    assert a == b
    cells = [x for t in a["tables"].values() for x in t["cells"]]
    assert not a["revealed"] and all(x["unseen_net"] is None and x["verdict"] != "kept" for x in cells)
    seen = web.post("/api/seasonality", json={"dataset": "a", "unseen": UNSEEN, "reveal": True}).json()
    after = [x for t in seen["tables"].values() for x in t["cells"]]
    assert any(x["unseen_net"] is not None for x in after) and seen["cut"] == a["cut"]
    assert [(x["mean"], x["n"], x["p_all"]) for x in after] == [(x["mean"], x["n"], x["p_all"]) for x in cells]  # opening changes nothing on the past
