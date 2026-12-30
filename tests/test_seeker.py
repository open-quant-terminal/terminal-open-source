import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import api, data, prop, seeker
from openterminal.connectors import demo
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.strategy import generate, run

from .test_tribunal import wait

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from calibrate_tribunal import ACCOUNT, market  # noqa: E402


@pytest.fixture(scope="module")
def noise():
    return demo("SEEK", "1h", 4000)


@pytest.fixture(scope="module")
def planted():
    seen = []
    r = seeker.search("capital", {"m": market(12, 0.12, 9000)}, minutes=3, most=300, remember=False, tell=lambda done, **k: seen.append((done, k)))
    return r, seen


def test_a_planted_edge_is_found(planted):
    r, _ = planted
    assert r["outcome"] == "found" and r["sheets"][0]["status"] == "solid" and r["risk"]["beats_luck"]
    s = r["sheets"][0]
    assert s["sealed"]["return"] > 0 and s["p_corrected"] <= 0.05 and s["tribunal"]["verdict"]["name"] == "Good" and s["risk"] <= 0.01


def test_what_the_screen_receives(planted):
    r, seen = planted
    json.dumps(api.clean(r))
    assert [d for d, _ in seen] == sorted(d for d, _ in seen) and seen[-1][0] == 100
    points = [k["point"] for _, k in seen if k.get("point")]
    assert {p["status"] for p in points} >= {"out", "kept", "refined"} and all(p["x"] >= 0 for p in points)
    rows = {f["id"]: f for f in r["funnel"]}
    assert rows["screen"]["in"] == 300 and rows["screen"]["out"] <= 300 and rows["distinct"]["out"] == rows["sealed"]["in"] == len(r["sheets"]) <= 3
    assert all(f["state"] == "done" for f in r["funnel"]) and r["risk"]["attempts"] >= 300
    assert any("tribunal" in (k.get("live") or {}) for _, k in seen)


@pytest.mark.parametrize("goal, account", [("capital", None), ("challenge", ACCOUNT), ("funded", ACCOUNT)])
def test_noise_gives_nothing(noise, goal, account):
    r = seeker.search(goal, {"m": noise}, account, minutes=2, most=120, seed=3)
    assert r["outcome"] == "nothing" and r["title"]["text"] == "Aucune stratégie validée" and r["tips"] and r["risk"]["attempts"] >= 120
    assert all(s["status"] != "solid" for s in r["sheets"])


def test_nothing_reads_the_sealed_part_before_the_end(noise):
    """Other prices under the seal: same attempts, same choices, same finalists."""
    k = len(noise) - int(len(noise) * 0.3)
    other = noise.copy()
    other.loc[k:, ["open", "high", "low", "close"]] *= np.linspace(1, 2, len(noise) - k)[:, None]
    a, b = (seeker.search("capital", {"m": d}, minutes=2, most=100, seed=5, remember=False) for d in (noise, other))
    assert a["sheets"] and {s["id"] for s in a["sheets"]} == {s["id"] for s in b["sheets"]} and a["risk"] == b["risk"]
    x, y = ({s["id"]: s for s in r["sheets"]} for r in (a, b))
    assert all(x[i]["learned"] == y[i]["learned"] and x[i]["sealed"] != y[i]["sealed"] for i in x)


def test_opening_the_same_seal_again_costs_more():
    assert seeker.opened("m", "2025-01", "2025-06", 3) == 0
    assert seeker.opened("m", "2025-05", "2025-09", 2) == 3   # overlaps
    assert seeker.opened("m", "2025-10", "2025-12", 1) == 0 and seeker.opened("n", "2025-01", "2025-06", 1) == 0
    assert seeker.opened("m", "2025-01", "2025-06", 1) == 5


def test_holm():
    assert seeker.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert seeker.holm([0.01], before=9) == pytest.approx([0.1]) and seeker.holm([0.5, 0.6]) == [1.0, 1.0]


@pytest.mark.parametrize("n", [0, 3, 8, 15])
def test_days_are_those_of_the_prop_page(noise, n):
    r = run(generate(20, 2)[n], Cache(noise))
    day = noise["timestamp"].dt.floor("D").to_numpy()
    ours, theirs = seeker.days(r, np.flatnonzero(np.r_[True, day[1:] != day[:-1]])), prop.daily(r)[0]
    for a, b, name in zip(ours, theirs, prop.Days._fields, strict=True):
        assert np.allclose(a, b, atol=1e-12), name


def test_loses_after_sees_what_the_ranking_misses():
    """Trials without edge but with unequal costs: the ranking looks fine, the money does not. A real edge passes both."""
    rng = np.random.default_rng(0)

    def blocks(mean):
        x = rng.normal(0, 1, (200, 10, 300)) + mean[:, None, None]
        return [np.array([t.sum(axis=1), (t**2).sum(axis=1)]) for t in x]
    costly = blocks(-np.linspace(0, 0.3, 200))
    assert seeker.overfitting(costly) < 0.35 and seeker.after(costly) > 0.3
    assert seeker.after(blocks(np.r_[0.3, np.zeros(199)])) == 0


def test_twins_are_dropped(noise):
    s = seeker.Search("capital", {"m": noise}, None, 60, 0.01, Costs(), Account(), 0, 100, 3, lambda s: True, False, lambda *a, **k: None)
    found = [f for f in (s.measure(x, s.markets[0])[0] for x in generate(60, 1)) if f]
    twin = replace(found[0], id="twin", spec={**found[0].spec, "tp_atr": found[0].spec["tp_atr"] * 1.01})
    kept = s.distinct([found[0], twin, *found[1:]], 5)
    assert kept[0] is found[0] and twin not in kept and len(kept) > 1


def test_refusals_say_what_to_do(noise):
    alone = next(a["id"] for a in prop.catalogue()["accounts"] if not a["targets"] and prop.rules_of(a))
    for kw, words in (({"goal": "challenge"}, "Choisis un compte"), ({"goal": "challenge", "account": alone}, "compte financé"), ({"goal": "riches"}, "Choisis un objectif"),
                      ({"goal": "capital", "loss": 0.5}, "entre 0 et 10"), ({"goal": "capital", "markets": {"m": noise.head(500)}}, "historique plus long"),
                      ({"goal": "capital", "markets": {}}, "Choisis au moins un marché")):
        with pytest.raises(ValueError, match=words):
            seeker.search(**{"markets": {"m": noise}, **kw})


def test_time_is_respected(noise):
    begin = time.monotonic()
    r = seeker.search("capital", {"m": noise, "n": demo("OTHER", "1h", 3000)}, minutes=0.1, remember=False)
    assert time.monotonic() - begin < 20 and {m["dataset"] for m in r["markets"]} == {"m", "n"}


def test_route_and_cancel(noise):
    data.save("d", noise)
    web = TestClient(api.app)
    assert "capital" in web.get("/api/seeker").json()["goals"]
    j = wait(web, web.post("/api/jobs/seeker", json={"goal": "capital", "datasets": ["d"], "attempts": 60}))
    assert j["result"]["risk"]["attempts"] >= 60 and j["points"] and j["live"]["funnel"][-1]["state"] == "done"
    r = web.post("/api/jobs/seeker", json={"goal": "capital", "datasets": ["d"], "minutes": 10})
    while not web.get(f"/api/jobs/{r.json()['id']}").json()["live"].get("attempts"):
        time.sleep(0.02)
    web.post(f"/api/jobs/{r.json()['id']}/cancel")
    assert "result" not in wait(web, r, ("cancelled",))
    assert web.post("/api/jobs/seeker", json={"goal": "challenge", "datasets": ["d"]}).status_code == 400
