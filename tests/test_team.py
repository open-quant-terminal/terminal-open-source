"""Several strategies on one account, and the search for the settings of that account."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import data, prop, prop_plan, team
from openterminal.api import app
from openterminal.connectors import demo
from openterminal.engine import Account, Costs, Result
from openterminal.indicators import Cache
from openterminal.prop import Days, Rules
from openterminal.strategy import library

LIB = library()
FREE = Costs(0, 0, 0)


def seat(k=3, symbol="AAA", tf="1h", bars=12000, costs=Costs(1, 1, 0.5), account=Account(), share=0.7):
    c = Cache(demo(symbol, tf, bars))
    n = len(c.df)
    return team.Seat(LIB[k]["name"], symbol, LIB[k], c, costs, account, 0, int(n * share), n)


def line(moves, start="2024-01-01", freq="1h", entries=(), worst=None, best=None, cash=1000.0):
    eq = cash * np.cumprod(1 + np.asarray(moves, "float64"))
    trades = np.zeros((len(entries), 8))
    trades[:, 0] = entries
    return Result(pd.Series(pd.date_range(start, periods=len(eq), freq=freq, tz="UTC")), eq, eq if worst is None else np.asarray(worst, "float64"), np.zeros(len(eq)), trades, {},
                  eq if best is None else np.asarray(best, "float64"))


def same(a: Days, b: Days, tol=1e-9):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=tol)


# ---------------------------------------------------------------- one account

def test_a_seat_is_the_backtest_of_the_other_screens():
    from openterminal.report import tested
    s = seat()
    for size, opened in ((1.0, False), (2.0, False), (0.5, True)):
        want = tested(s.spec, s.cache, s.costs, prop.resized(s.account, size), 0, s.last if opened else s.seal)[0]
        got = s.result(size, 1.0, opened)
        np.testing.assert_array_equal(got.equity, want.equity)
        np.testing.assert_array_equal(got.trades, want.trades)


def test_a_silent_partner_changes_nothing():
    real = seat().result()
    ts = pd.DatetimeIndex(real.timestamps)
    quiet = Result(real.timestamps, np.full(len(ts), 500.0), np.full(len(ts), 500.0), np.zeros(len(ts)), np.empty((0, 8)), {}, np.full(len(ts), 500.0))
    (a, x), (b, y) = prop.daily(team.together([real, quiet])), prop.daily(real)
    same(a, b)
    assert x == pytest.approx(y)


def test_two_strategies_by_hand():
    n = 24 * 40
    a, b = np.zeros(n), np.zeros(n)
    a[24 + 3], b[24 + 10] = -0.03, 0.02   # the second day: one falls at 3h, the other rises at 10h
    a[48 + 5], b[48 + 5] = -0.02, -0.01   # the third: both fall at 5h
    days, _ = prop.daily(team.together([line(a, entries=[27]), line(b, entries=[53])]))
    np.testing.assert_allclose(days.ret[:4], [0, -0.01, -0.03, 0], atol=1e-12)
    np.testing.assert_allclose(days.low[:4], [0, -0.03, -0.03, 0], atol=1e-12)
    np.testing.assert_allclose(days.high[:4], 0, atol=1e-12)
    np.testing.assert_allclose(days.traded[:4], [0, 1, 1, 0])


def test_worst_points_are_added_only_when_they_happen_together():
    n = 24 * 40
    eq = np.full(n, 1000.0)
    w1, w2 = eq.copy(), eq.copy()
    w1[24 + 2], w2[24 + 9] = 960, 970
    w1[48 + 4], w2[48 + 4] = 960, 970
    d, _ = prop.daily(team.together([line(np.zeros(n), worst=w1), line(np.zeros(n), worst=w2)]))
    np.testing.assert_allclose(d.low[1:3], [-0.04, -0.07], atol=1e-12)


def test_a_daily_bar_meets_every_hour_of_its_day():
    n = 40
    slow = line(np.zeros(n), freq="1D", worst=np.where(np.arange(n) == 1, 950, 1000))
    w = np.full(24 * n, 1000.0)
    w[24 + 15] = 980
    d, _ = prop.daily(team.together([slow, line(np.zeros(24 * n), worst=w)]))
    assert d.low[1] == pytest.approx(-0.07) and d.low[2] == 0


def test_the_leverage_is_shared():
    account = Account(risk=0.5, allocation=5, max_leverage=4)
    seats = [seat(k, s, costs=FREE, account=account, bars=3000) for k, s in ((3, "AAA"), (9, "BBB"), (3, "CCC"), (41, "DDD"))]
    mix = team.Mix(tuple(seats), (0.4, 0.3, 0.2, 0.1))
    asked = []
    for s, z in zip(mix.seats, mix.sizes, strict=True):
        r = s.result(z, z / sum(mix.sizes))
        i = r.trades[:, 0].astype(int)
        asked.append((r.trades[:, 3] * r.trades[:, 5] / r.equity[np.maximum(i - 1, 0)]).max())
    assert sum(asked) <= 4 * 1.02


def test_twins_leave_and_the_rest_share_the_risk():
    seats = [seat(3, "AAA"), seat(9, "BBB"), seat(20, "CCC"), seat(33, "DDD"), seat(3, "AAA"), seat(41, "EEE")]
    mix, info = team.build(seats)
    assert len(mix.seats) == 5 and [x["why"] for x in info["left"]] == ["twin"] and info["left"][0]["correlation"] > 0.99
    assert sum(x["weight"] for x in info["kept"]) == pytest.approx(1)
    alone = np.mean([prop.daily(s.result())[0].ret.std() for s in mix.seats])
    assert prop.daily(mix.result())[0].ret.std() == pytest.approx(alone, rel=0.15)  # as large as one of them alone
    with pytest.raises(ValueError, match="toutes les mêmes"):
        team.build([seat(3, "AAA") for _ in range(5)])


def test_every_market_pays_its_own_costs():
    cheap, dear = seat(costs=FREE), seat(costs=Costs(20, 10, 10))
    partner = seat(9, "BBB")
    a, b = (prop.daily(team.Mix((s, partner), (0.5, 0.5)).result())[0].ret for s in (cheap, dear))
    assert np.prod(1 + b) < np.prod(1 + a) * 0.95


def test_the_days_kept_aside_are_never_read():
    seats = [seat(k, s, bars=4000) for k, s in ((3, "AAA"), (9, "BBB"), (20, "CCC"), (33, "DDD"), (41, "EEE"))]
    broken = []
    for s in seats:
        df = s.cache.df.copy()
        df.loc[s.seal:, ["open", "high", "low", "close"]] *= np.linspace(1, 7, len(df) - s.seal)[:, None]
        broken.append(replace(s, cache=Cache(df), kept={}))
    (a, x), (b, y) = team.build(seats), team.build(broken)
    assert x == y
    np.testing.assert_array_equal(a.result().equity, b.result().equity)
    assert not np.array_equal(a.result(1.0, True).equity, b.result(1.0, True).equity)


# ---------------------------------------------------------------- a year on the funded account

def drift(mean, n=600, sd=0.008, seed=0):
    r = np.random.default_rng(seed).normal(mean, sd, n)
    return Days(r, np.minimum(r, 0) - 0.002, np.maximum(r, 0) + 0.002, np.maximum(-r, 0) + 0.003, np.ones(n))


KINDS = [Rules(targets=(), payout_days=14),
         Rules(targets=(), max_loss=0.04, drawdown="trailing_eod", lock=0.0, daily_loss=0.02, daily_ends_account=False, payout_winning_days=5, payout_day_profit=0.002),
         Rules(targets=(), max_loss=0.06, drawdown="trailing_intraday", lock=0.001, payout_traded_days=8, payout_cap=0.03, payout_part=0.5, consistency_funded=0.4),
         Rules(targets=(), max_loss=0.05, drawdown="static", drawdown_funded="trailing_eod", lock_funded=0.0, payout_buffer=0.01, payout_minimum=0.012, payout_profit=0.02)]


@pytest.mark.parametrize("rules", KINDS)
def test_the_first_withdrawal_is_the_one_of_the_simulator(rules):
    days = drift(0.0008)
    want = prop.play(days, rules, [1.0], 800, 3, 1.4)[0][0]
    got = prop_plan.lives(days, rules, 1.4, paths=800, seed=3, horizon=250, length=250)
    paid = want[:, 2] == prop.PASSED
    np.testing.assert_array_equal(got[:, 1] > 0, paid)
    np.testing.assert_array_equal(got[paid, 2], want[paid, 3])
    one = got[:, 1] == 1
    np.testing.assert_allclose(got[one, 0], want[one, 4], atol=1e-12)


def test_a_steady_year_by_hand():
    calm = Days(*(np.full(50, v) for v in (0.001, 0.0, 0.001, 0.0, 1.0)))
    rules = Rules(targets=(), payout_days=0)
    all_out = prop_plan.lives(calm, rules, 1.0, paths=1, horizon=100)[0]
    assert all_out[1] == 10 and all_out[2] == 10 and all_out[3] == 1       # +1% every ten days, everything withdrawn each time
    assert all_out[0] == pytest.approx(10 * (1.001 ** 10 - 1))
    kept = prop_plan.lives(calm, rules, 1.0, leave=0.02, paths=1, horizon=100)[0]
    assert kept[2] == 30 and kept[0] < all_out[0]                          # two percent stay on the account first
    half = prop_plan.lives(calm, rules, 1.0, take=0.5, paths=1, horizon=100)[0]
    assert half[2] == 20 and half[3] == 1


def test_emptying_a_trailing_account_ends_it():
    rules = Rules(targets=(), max_loss=0.04, drawdown="trailing_eod", lock=0.0)
    calm = Days(*(np.full(50, v) for v in (0.002, 0.0, 0.002, 0.0, 1.0)))
    empty = prop_plan.lives(calm, rules, 1.0, paths=1, horizon=200)[0]
    assert empty[1] == 1 and empty[3] == 0
    assert prop_plan.lives(calm, rules, 1.0, leave=0.03, paths=1, horizon=200)[0][3] == 1


def test_measure_agrees_with_the_simulator():
    days, rules = drift(0.0008), Rules(price=0.005, refunded=True)
    m = prop_plan.measure(days, days, rules, 1.4, 1, 0, 4000, 0)
    assert m["pass"] == prop.challenge((days, 1.4), rules)["pass"]
    assert m["cost"] == pytest.approx(0.005 * (1 - m["paid"])) and m["money"] == pytest.approx(m["pass"] * m["earned"] - m["cost"])


# ---------------------------------------------------------------- the judge

def test_the_judge_sees_a_real_gain_and_refuses_an_invented_one():
    r = Rules(targets=(0.08,))
    weak, strong = drift(0.0002, 260), drift(0.0018, 260)
    assert prop_plan.judge((weak, weak, 1, 0), (strong, strong, 1, 0), r, 1.4, "pass")["verdict"] == "good"
    assert prop_plan.judge((strong, strong, 1, 0), (weak, weak, 1, 0), r, 1.4, "pass")["verdict"] == "fail"
    again = prop_plan.judge((weak, weak, 1, 0), (weak, weak, 1, 0), r, 1.4, "pass")
    assert again["gain"] == 0 and again["verdict"] == "fail"


def test_only_what_is_proven_is_kept():
    rules, live = Rules(targets=(0.08,)), []
    r = prop_plan.search(team.alone(seat(bars=9000)), rules, "pass", False, {"other": Rules(targets=(0.05,))}, lambda n, **k: live.append(n))
    first, plan = prop_plan.asdict(prop_plan.Plan()), prop_plan.asdict(prop_plan.Plan())
    for m in r["moves"]:
        assert m["from"] == plan
        if m["verdict"] == "good":
            plan = m["to"]
            assert m["low"] > 0
    assert r["plan"] == plan and r["kept"] == (plan != first) and "unseen" not in r and "unseen" not in r["after"]
    assert r["chosen_on"] + r["checked_on"] == r["days"] and r["rivals"][0]["id"] == "other"
    assert max(live) <= prop_plan.steps(team.alone(seat(bars=9000)))
    assert r["before"]["learned"]["pass"] == prop.challenge(prop.daily(seat(bars=9000).result()), rules)["pass"]  # the very figure of the simulator


def test_the_search_never_reads_the_days_kept_aside():
    s = seat(bars=6000)
    df = s.cache.df.copy()
    df.loc[s.seal:, ["open", "high", "low", "close"]] *= np.linspace(1, 7, len(df) - s.seal)[:, None]
    a, b = (prop_plan.search(team.alone(x), Rules(), "money") for x in (s, replace(s, cache=Cache(df), kept={})))
    assert a == b


def test_shapes_keep_the_same_total():
    got = prop_plan.shapes(team.alone(seat()))
    assert got["same"].sizes == (1.0,) and "around" in got and sum(got["around"].sizes) == pytest.approx(1)
    assert len({s.name for s in got["around"].seats}) == len(got["around"].seats) >= 4
    stopped = {**LIB[3], "sl_atr": 2.0}
    wide = prop_plan.shapes(team.alone(replace(seat(), spec=stopped, kept={})))
    assert wide["wide"].seats[0].spec["sl_atr"] == 3 and wide["wider"].seats[0].spec["sl_atr"] == 4 and stopped["sl_atr"] == 2


# ---------------------------------------------------------------- the server

@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))
    names = []
    for s in ("AAA", "BBB", "CCC", "DDD", "EEE"):
        data.save(f"demo_{s}_1h", demo(s, "1h", 9000))
        names.append(f"demo_{s}_1h")
    return TestClient(app, base_url="http://127.0.0.1:8765"), [{"dataset": n, "spec": LIB[k]} for n, k in zip(names, (3, 9, 20, 33, 41), strict=True)]


def test_the_team_challenge(desk):
    web, items = desk
    r = web.post("/api/challenge/team", json={"items": items, "unseen": 0.3})
    assert r.status_code == 200, r.text
    r = r.json()
    assert r["opened"] is False and set(r["by_part"]) == {"past"} and len(r["team"]["kept"]) == 5
    assert next(x for x in r["by_scale"] if x["scale"] == 1)["pass"] == r["pass"]
    wide = web.post("/api/challenge/team", json={"items": items, "unseen": 0.3, "reveal": True, "part": "past"}).json()
    assert wide["pass"] == r["pass"] and wide["team"] == r["team"] and wide["by_part"]["unseen"]  # opening the end changes nothing to the beginning
    assert web.post("/api/challenge/team", json={"items": items[:4]}).status_code == 400


def test_a_team_of_one_is_the_challenge_of_the_simulator(desk):
    web, items = desk
    for part, reveal in (("past", False), ("unseen", True), ("all", True)):
        a = web.post("/api/challenge", json={**items[0], "unseen": 0.3, "reveal": reveal, "part": part}).json()
        b = web.post("/api/challenge/team", json={"items": items[:1], "unseen": 0.3, "reveal": reveal, "part": part}).json()
        assert b.pop("team") is None and a == b


def test_a_futures_account_wants_futures(desk):
    web, items = desk
    data.save("yahoo_EURUSD=X_1h", demo("AAA", "1h", 9000))
    items = [{**items[0], "dataset": "yahoo_EURUSD=X_1h"}, *items[1:]]
    futures = next(a["id"] for a in prop.catalogue()["accounts"] if a["kind"] == "futures" and prop.rules_of(a))
    for path in ("/api/challenge/team", "/api/jobs/prop-plan"):
        assert web.post(path, json={"items": items, "account": futures}).status_code == 400


def test_the_plan_job(desk):
    import time
    web, items = desk
    account = next(a["id"] for a in prop.catalogue()["accounts"] if a["kind"] == "cfd" and prop.rules_of(a) and a["targets"])
    rules = prop.asdict(prop.rules_of(next(a for a in prop.catalogue()["accounts"] if a["id"] == account)))
    jid = web.post("/api/jobs/prop-plan", json={"items": items[:1], "account": account, "goal": "fast", "rules": rules}).json()["id"]
    for _ in range(600):
        j = web.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert j["state"] == "done", j.get("error")
    r = j["result"]
    assert len(r["moves"]) == 4 and account in {x["id"] for x in r["rivals"]} and r["team"] is None and r["data"]


def test_markets_that_share_too_few_days_are_named(desk):
    web, items = desk
    data.save("demo_NEW_1h", demo("AAA", "1h", 9000).iloc[-1500:].reset_index(drop=True))
    for path in ("/api/challenge/team", "/api/portfolio"):
        r = web.post(path, json={"items": [*items[:4], {**items[4], "dataset": "demo_NEW_1h"}], "unseen": 0.3})
        assert r.status_code == 400 and "NEW commence le" in r.json()["detail"] and "jamais vue" in r.json()["detail"]
