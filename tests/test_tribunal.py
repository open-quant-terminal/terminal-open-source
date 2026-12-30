import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import api, data, tribunal
from openterminal.connectors import demo
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.robust import random_entries
from openterminal.strategy import generate, library, run

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from calibrate_tribunal import follower, market  # noqa: E402

IDS = [k for k, _ in tribunal.ORDER]


def wait(web, r, end=("done",)):
    assert r.status_code == 200, r.text
    for _ in range(1200):
        j = web.get(f"/api/jobs/{r.json()['id']}").json()
        if j["state"] in ("done", "failed", "cancelled"):
            assert j["state"] in end, j
            return j
        time.sleep(0.02)
    raise AssertionError("job too long")


@pytest.fixture(scope="module")
def strong():
    return tribunal.judge(follower(), Cache(market(5, 0.09, 12_000)), reveal=True)


def test_a_planted_edge_is_good(strong):
    assert strong["verdict"]["name"] == "Good", [(t["id"], t["state"]) for t in strong["trials"]]
    assert [t["id"] for t in strong["trials"]] == IDS and strong["opened"]


def test_noise_is_rarely_good():
    """The promise is 5% at most. Market Z1 is a lucky draw that the tribunal does clear: it stays in the sample."""
    names = [tribunal.judge(generate(1, i)[0], Cache(demo(f"Z{i}", "1h", 2500)), reveal=True, seed=i)["verdict"]["name"] for i in range(40)]
    assert names.count("Good") <= 2 and names.count("Échec") >= 30


def test_no_figure_goes_below_minus_100_percent():
    """An account multiplied by more than ten: in money, what is left without the best trades is far below the first capital."""
    c = Cache(market(5, 0.12, 12_000))
    r = tribunal.judge(follower(), c, Costs(), Account(allocation=3), unseen=0)
    done = run(follower(), c, Costs(), Account(allocation=3))
    pnl = np.sort(done.trades[:, 6])[::-1]
    by = {t["id"]: t for t in r["trials"]}
    cut = by["few"]["draw"]["mark_x"]
    assert done.metrics["total_return"] > 10 and (pnl.sum() - pnl[:cut * 3].sum()) / 10_000 < -1   # the old measure
    for t in r["trials"]:
        if t["unit"] == "share":
            d = t["draw"]
            assert all(v >= -1 for v in [t["value"] or 0, *d.get("values", []), *d.get("samples", []), *(d.get("y") or [])]), t["id"]
    # Checked by hand: trades one after the other, the best ones left out.
    equity = np.r_[done.equity[0], done.equity]
    x = np.sort([t[6] / equity[int(t[0])] for t in done.trades])[::-1]
    assert by["few"]["value"] == pytest.approx(np.prod(1 + x[cut:]) - 1) and by["few"]["draw"]["y"][0] == pytest.approx(done.metrics["total_return"], rel=0.05)
    known = np.prod([1 + v for v in by["regimes"]["draw"]["values"]])
    assert known / (1 + max(by["regimes"]["draw"]["values"])) - 1 == pytest.approx(by["regimes"]["value"], rel=0.2)  # apart from the first trades, whose climate is unknown


def test_a_closed_seal_forbids_good_and_leaks_nothing():
    a = market(5, 0.09, 6000)
    b = a.copy()
    b.loc[4200:, ["open", "high", "low", "close"]] *= np.linspace(1, 3, 1800)[:, None]
    x, y = (tribunal.judge(follower(), Cache(d), reveal=False) for d in (a, b))
    assert x["verdict"]["name"] == "Doute" and x["trials"] == y["trials"] and x["metrics"] == y["metrics"]
    assert not x["opened"] and x["sample"]["sealed_bars"] == 1800
    z = tribunal.judge(follower(), Cache(b), reveal=True)
    assert z["trials"][:-1] == y["trials"][:-1] and z["trials"][-1] != y["trials"][-1]


def test_attempts_only_make_it_harder():
    c = Cache(market(3, 0.05, 6000))
    v = [next(t["value"] for t in tribunal.judge(follower(), c, tries=n)["trials"] if t["id"] == "tries") for n in (1, 100, 100_000)]
    assert v[0] > v[1] > v[2]


def test_random_dates_are_those_of_the_robustness_page(bars):
    c, s = Cache(bars), library()[20]
    ours = np.array(list(tribunal.random_dates(s, c, Costs(), Account(), 60, 7)))
    theirs = random_entries(s, c, Costs(), Account(), 60, 7)
    assert np.median(ours) == theirs["median"] and (1 + (ours >= theirs["real"]).sum()) / 61 == theirs["p"]


def test_noisy_bars_are_possible_and_close(bars):
    c = Cache(bars)
    d = tribunal.noisy(c, np.random.default_rng(0)).df
    assert (d["high"] >= d[["open", "close"]].max(axis=1)).all() and (d["low"] <= d[["open", "close"]].min(axis=1)).all() and (d["low"] > 0).all()
    atr = c.get("ATR", {"timeperiod": 14})[0][20:]
    assert np.std((d["close"] - bars["close"]).to_numpy()[20:] / atr) == pytest.approx(tribunal.NOISE, rel=0.05)


def test_neighbours_move_every_setting():
    s, rng = library()[0], np.random.default_rng(0)
    base = {x["p"]["timeperiod"] for c in s["long"] for x in (c["a"], c["b"])}
    for _ in range(50):
        new = {x["p"]["timeperiod"] for c in tribunal.neighbour(s, rng)["long"] for x in (c["a"], c["b"])}
        assert not new & base and all(min(abs(n - b) / b for b in base) <= 0.31 for n in new)


def test_costs_trial_against_the_engine(strong):
    c = Cache(market(5, 0.09, 12_000).iloc[:8400].reset_index(drop=True))
    double = run(follower(), c, Costs(4, 2, 2)).metrics["total_return"]
    assert next(t["value"] for t in strong["trials"] if t["id"] == "costs") == pytest.approx(double)


def fake(**states):
    return [{"id": k, "name": k, "reason": {}, "state": states.get(k, "pass")} for k in IDS]


@pytest.mark.parametrize("states, name", [
    ({}, "Good"), ({"few": "doubt", "hold": "doubt"}, "Good"), ({"few": "doubt", "hold": "doubt", "delay": "doubt"}, "Doute"), ({"delay": "fail"}, "Doute"),
    ({"unseen": "doubt"}, "Doute"), ({"tries": "none"}, "Doute"), ({"luck": "fail"}, "Échec"), ({"delay": "fail", "few": "fail", "hold": "fail"}, "Échec")])
def test_the_written_rules(states, name):
    assert tribunal.verdict(fake(**states))["name"] == name


def test_too_few_trades_or_bars(bars):
    never = {"name": "x", "long": [{"a": "close", "op": "<", "b": 0}]}
    r = tribunal.judge(never, Cache(bars), reveal=True)
    assert r["verdict"]["name"] != "Good" and next(t for t in r["trials"] if t["id"] == "luck")["state"] == "none"
    with pytest.raises(ValueError, match="300 bougies"):
        tribunal.judge(never, Cache(bars.head(350)))


def test_live_data_grows():
    seen = []
    tribunal.judge(follower(), Cache(market(5, 0.09, 3000)), tell=lambda done, stage=None, log=None, live=None: seen.append((done, live or {})))
    luck = [x for _, x in seen if x.get("trial") == "luck" and x.get("samples")]
    assert len(luck) >= 20 and len(luck[0]["samples"]) < len(luck[-1]["samples"]) and luck[0]["real"] is not None
    assert [d for d, _ in seen] == sorted(d for d, _ in seen) and len(seen[-1][1]["trials"]) == 12


def test_route(bars):
    data.save("d", bars)
    web = TestClient(api.app)
    assert [t["id"] for t in web.get("/api/tribunal").json()["trials"]] == IDS
    j = wait(web, web.post("/api/jobs/tribunal", json={"dataset": "d", "spec": library()[20]}))
    assert j["result"]["verdict"]["name"] in ("Doute", "Échec") and len(j["live"]["trials"]) == 12
    assert web.post("/api/jobs/tribunal", json={"dataset": "none", "spec": library()[20]}).status_code == 404


def test_a_job_can_be_stopped():
    web, gate = TestClient(api.app), []

    def work(tell):
        while True:
            gate.append(1)
            try:
                tell(len(gate) % 90)
            except Exception:  # noqa: S110  (a careless job must stop too)
                pass
            time.sleep(0.005)
    a, b, c = (api.submit("t", 100, work) for _ in range(3))  # two workers: the third one waits
    while web.get(f"/api/jobs/{a['id']}").json()["state"] != "running":
        time.sleep(0.01)
    assert web.post(f"/api/jobs/{c['id']}/cancel").json()["state"] == "cancelled"
    for x in (a, b):
        web.post(f"/api/jobs/{x['id']}/cancel")
    for x in (a, b, c):
        for _ in range(200):
            if web.get(f"/api/jobs/{x['id']}").json()["state"] == "cancelled":
                break
            time.sleep(0.01)
        else:
            raise AssertionError("still running")
    size = len(gate)
    time.sleep(0.05)
    assert len(gate) == size and api._pool.submit(lambda: 1).result(2) == 1
    assert web.post("/api/jobs/none/cancel").status_code == 404
