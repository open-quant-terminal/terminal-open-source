import numpy as np
import pandas as pd
import pytest

from openterminal import prop
from openterminal.connectors import demo
from openterminal.engine import Account, Costs, Result, backtest
from openterminal.indicators import Cache
from openterminal.prop import Days, Rules, daily, play, rates
from openterminal.strategy import generate, library, run

ONE = {"targets": (0.08,), "max_loss": 0.10, "daily_loss": 0.05, "min_days": 0}


def flat(ret, low=None, high=None, drop=None):
    r = np.asarray(ret, "float64")
    return Days(r, np.minimum(r, 0) if low is None else np.asarray(low, "float64"), np.maximum(r, 0) if high is None else np.asarray(high, "float64"),
                np.maximum(-r, 0) if drop is None else np.asarray(drop, "float64"), np.ones(len(r)))


def fake(moves):
    ts = pd.Series(pd.date_range("2024-01-01", periods=len(moves) + 1, freq="1D", tz="UTC"))
    eq = np.r_[1.0, np.cumprod(1 + np.asarray(moves))] * 1000
    return Result(ts, eq, eq, np.ones(len(moves) + 1), np.empty((0, 8)), {})


def test_extremes():
    r = Rules(**ONE)
    assert prop.challenge(fake([0.01] * 100), r, 300)["pass"] == 1
    assert prop.challenge(fake([-0.06] * 100), r, 300)["daily_loss"] == 1
    assert prop.challenge(fake([-0.02] * 100), r, 300)["total_loss"] == 1
    assert prop.challenge(fake([0.0] * 100), r, 300)["timeout"] == 1


def test_known_probability():
    # Fair compounded +-1% steps: 8 net wins reach +8%, 11 net losses reach -10%, so 11/19. The second phase asks for +5%: 5 wins, 11/16.
    days = np.random.default_rng(0).permutation(np.repeat([-0.01, 0.01], 2000))
    out, _ = play(flat(days), Rules(**{**ONE, "targets": (0.08, 0.05), "max_days": 1000}), [1], 5000, 1)
    assert (out[0, :, 5] >= 1).mean() == pytest.approx(11 / 19, abs=0.03)
    assert (out[0, :, 0] == prop.PASSED).mean() == pytest.approx(11 / 19 * 11 / 16, abs=0.03)


@pytest.mark.parametrize(("kind", "lock"), [("static", None), ("trailing_eod", None), ("trailing_eod", 0.0), ("trailing_intraday", 0.0)])
def test_luck_formula(kind, lock):
    step = np.random.default_rng(0).permutation(np.tile([-0.002, 0.002], 2000))
    r = Rules(targets=(0.06,), max_loss=0.04, drawdown=kind, lock=lock, daily_loss=0, min_days=0, max_days=1000)
    days = flat(step, drop=np.zeros(len(step)))
    assert abs(rates(days, r, [2.0], 3000)[0] - prop.luck(r)) < 0.05


def day_by_day(days, order, scale, r):
    """The same rules written a second time, without any array trick, from the text of the contracts."""
    def phase(at, target, lock, cap, steady, kind):
        balance, peak, day, results, traded, start = 1.0, 1.0, 0, [], 0, at
        while day < cap:
            j = order[at % len(order)]
            at, day = at + 1, day + 1
            opening = balance
            trailing = kind != "static"
            floor = 1 - r.max_loss
            if trailing:
                floor = peak - r.max_loss
                if lock is not None:
                    floor = min(floor, 1 + lock)
            worst = opening * (1 + days.low[j] * scale)
            daily_level = opening - r.daily_loss if r.daily_loss else -np.inf
            if worst <= daily_level and daily_level > floor:
                if r.daily_ends_account:
                    return "day", at, day, 0
                balance = daily_level
            elif worst <= floor:
                return "total", at, day, 0
            else:
                balance = opening * (1 + days.ret[j] * scale)
                if kind == "trailing_intraday":
                    peak = max(peak, opening * (1 + days.high[j] * scale))
                    moved = peak - r.max_loss
                    locked = lock is not None and moved > 1 + lock
                    if balance <= (1 + lock if locked else moved) or (not locked and opening * days.drop[j] * scale >= r.max_loss):
                        return "total", at, day, 0
            peak = max(peak, balance)
            results.append(balance - opening)
            traded += 1 if days.traded[j] or balance == daily_level else 0
            profit = balance - 1
            if steady and max([0, *results]) > steady * profit:
                continue
            if target:
                if profit >= target - 1e-12 and traded >= r.min_days:
                    return "passed", at, day, 0
            elif profit > 0 and profit >= r.payout_profit and day * 1.4 >= r.payout_days and traded >= r.payout_traded_days \
                    and sum(x > 0 and x >= r.payout_day_profit for x in results) >= r.payout_winning_days:
                amount = (profit - r.payout_buffer) * r.payout_part
                if r.payout_cap:
                    amount = min(amount, r.payout_cap)
                if amount > 0 and amount >= max(r.payout_minimum, min(prop.WISH, r.payout_cap or prop.WISH)):
                    return "passed", at, day, amount
        return "time", start + cap, cap, 0

    at = 0
    for t in r.targets:
        state, at, _, _ = phase(at, t, r.lock, r.max_days or prop.LIMIT, r.consistency, r.drawdown)
        if state != "passed":
            return state, at, None, 0
    funded, _, _, amount = phase(at, 0, r.lock if r.lock_funded is None else r.lock_funded, 250, r.consistency_funded, r.drawdown_funded or r.drawdown)
    return "passed", at, funded, amount


NAMES = {1: "day", 2: "total", 3: "time", 4: "passed"}


@pytest.mark.parametrize("seed", range(60))
def test_twin(seed, monkeypatch):
    """Random rules and random days: the fast engine and the plain one agree account by account."""
    g = np.random.default_rng(seed)
    n = 400
    ret = g.normal(0.0006, 0.009, n)
    low, high = np.minimum(ret, 0) - g.exponential(0.004, n), np.maximum(ret, 0) + g.exponential(0.004, n)
    days = Days(ret, low, high, np.maximum(-ret, high - low) * g.uniform(0.4, 1, n), (g.random(n) > 0.2).astype(float))
    pick = g.choice
    r = Rules(targets=[(), (0.08,), (0.08, 0.05), (0.04, 0.04, 0.04)][g.integers(4)], max_loss=float(pick([0.04, 0.06, 0.1])), drawdown=str(pick(list(prop.DRAWDOWN))),
              drawdown_funded=str(pick(["", "static", "trailing_intraday"])),
             
              lock=[None, 0.0, 0.002][g.integers(3)], lock_funded=[None, 0.0][g.integers(2)], daily_loss=float(pick([0, 0.02, 0.05])), daily_ends_account=bool(g.integers(2)),
              min_days=int(pick([0, 5])), max_days=int(pick([0, 30])), consistency=float(pick([0, 0.4])), consistency_funded=float(pick([0, 0.3])), payout_days=int(pick([0, 14])),
              payout_traded_days=int(pick([0, 5])), payout_winning_days=int(pick([0, 5])), payout_day_profit=float(pick([0, 0.002])), payout_profit=float(pick([0, 0.02])),
              payout_minimum=float(pick([0, 0.01])), payout_cap=float(pick([0, 0.02])), payout_part=float(pick([1, 0.5])), payout_buffer=float(pick([0, 0.01])))
    out, _ = play(days, r, [1.5], 40, seed, 1.4)

    @prop.njit
    def draws(seed, paths, size):  # the draws of the engine, taken again in the same order
        np.random.seed(seed)
        o = np.empty((paths, size), np.int64)
        for p in range(paths):
            for b in range(size // prop.BLOCK):
                s = np.random.randint(0, n)
                for i in range(prop.BLOCK):
                    o[p, b * prop.BLOCK + i] = (s + i) % n
        return o
    size = ((len(r.targets) + 1) * max(r.max_days or prop.LIMIT, 250) // prop.BLOCK + 1) * prop.BLOCK
    for p, order in enumerate(draws(seed, 40, size)):
        state, at, funded, amount = day_by_day(days, order, 1.5, r)
        got = out[0, p]
        assert NAMES[int(got[0])] == state
        if r.targets:
            assert got[1] == at
        if funded:
            assert NAMES[int(got[2])] == funded and got[4] == pytest.approx(amount, abs=1e-12)


def test_days_keep_the_fall_from_the_peak_of_the_day():
    ts = pd.Series(pd.date_range("2024-01-01", periods=8, freq="6h", tz="UTC"))
    eq = np.array([100, 104, 101, 102, 102, 103, 99, 101.0])
    r = Result(ts, eq, eq - 1, np.r_[0, np.ones(7)], np.empty((0, 8)), {}, eq + 2)
    d, calendar = daily(r)
    assert d.ret == pytest.approx([0.02, 101 / 102 - 1])
    assert d.low == pytest.approx([-0.01, 98 / 102 - 1])
    assert d.high == pytest.approx([0.06, 105 / 102 - 1])
    assert d.drop == pytest.approx([(106 - 100) / 100, (105 - 98) / 102])  # best of an earlier bar, never of the same one
    assert calendar == pytest.approx(1.75)


def test_best_point_of_a_bar():
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC"), "open": [10, 10, 10, 11, 11.0], "high": [10, 12, 11, 12, 11.0], "low": [10, 9, 10, 10, 11.0],
                       "close": [10, 10, 11, 11, 11.0], "volume": 1.0})
    r = backtest(df, np.array([1, 1, 0, 0, 0]), costs=Costs(0, 0, 0), account=Account(1000, allocation=1))
    assert r.best.tolist() == [1000, 1200, 1100, 1100, 1100]
    assert (r.best >= r.equity).all() and (r.worst <= r.equity).all()


def test_catalogue():
    book = prop.catalogue()
    rows, known = book["accounts"], [a for a in book["accounts"] if prop.rules_of(a)]
    assert len({a["id"] for a in rows}) == len(rows) > 300 and len(known) > 200
    for a in rows:
        assert a["sources"] and all(s.startswith("https://") for s in a["sources"])
        assert a["kind"] in ("cfd", "futures", "crypto") and a["status"] in ("checked", "partial", "incomplete")
        assert all(0 < t <= 1 for t in a["targets"] if t is not None)
        assert a["max_loss"] is None or 0 < a["max_loss"] <= 0.5
        assert a["daily_loss"] is None or 0 < a["daily_loss"] <= 0.2
        assert a["share"] is None or 0.3 <= a["share"] <= 1
    r = prop.rules_of(next(a for a in rows if a["id"] == "ftmo_2step_100k"))
    assert r.targets == (0.10, 0.05) and r.max_loss == 0.10 and r.daily_loss == 0.05 and r.min_days == 4 and r.drawdown == "static" and r.refunded


def test_costs():
    r = Rules(**ONE, price=0.01, monthly=True, activation=0.002)
    out = np.array([[[4, 45, 4, 5, 0.02, 0], [2, 10, 0, 0, 0, 0]]])
    assert prop.bill(out, r, 1.4)[0] == pytest.approx([0.01 * 3 + 0.002, 0.01])
    assert prop.bill(out, Rules(**ONE, price=0.01, refunded=True), 1.4)[0] == pytest.approx([0, 0.01])


def test_search_judges_on_unseen_days(bars):
    seen = []
    r = prop.search(generate(60, 1), Cache(demo("PROP", "1h", 6000)), tell=lambda n, **k: seen.append((n, k)))
    assert r["tested"] == 60 and 0 < len(r["rows"]) <= 50 and sum(r["spread"]) == r["eligible"]
    assert all(0 <= x["unseen"] <= 1 and x["trades"] >= 30 for x in r["rows"])
    assert sum("rate" in k for _, k in seen) == 60 and sum(k.get("rate", -1) >= 0 for _, k in seen) == r["eligible"] == sum("path" in k for _, k in seen)
    kinds = [k["log"][0] for _, k in seen if k.get("log")]
    assert kinds[:2] == ["rules", "start"] and kinds[-1] == "end" and "best" in kinds
    with pytest.raises(ValueError, match="days"):
        prop.search(generate(3, 1), Cache(bars.head(1500)))


def sized(spec, cache, costs=Costs(), account=Account()):
    return {float(s): run(spec, cache, costs, prop.resized(account, s)) for s in prop.SCALES}


def test_a_larger_size_is_a_real_backtest():
    """The leverage cap holds at every size, and a strategy without a stop grows too."""
    cache, cap = Cache(demo("PROP", "1h", 4000)), Account(max_leverage=2)
    for spec in ({**library()[300], "sl_atr": 1}, {k: v for k, v in library()[300].items() if k not in ("sl_atr", "tp_atr")}):
        runs = sized(spec, cache, account=cap)
        for r in runs.values():
            value = r.trades[:, 3] * r.trades[:, 5] / np.array([r.equity[max(int(t[0]) - 1, 0)] for t in r.trades])
            assert value.max() <= 2 * 1.02
        assert np.median(runs[2.0].trades[:20, 5]) > np.median(runs[0.25].trades[:20, 5])
        for x in prop.sizes(runs, prop.Rules(), 300):
            assert x["pass"] == prop.challenge(runs[x["scale"]], prop.Rules(), 300)["pass"]


def test_only_days_with_an_entry_are_trading_days(cache):
    r = run(library()[300], cache)
    ts = r.timestamps.dt.floor("D")
    assert prop.daily(r)[0].traded.sum() == ts.iloc[r.trades[:, 0].astype(int)].nunique()


def test_compare_every_account(cache):
    rows = prop.compare(sized(library()[300], cache), 40)
    assert len(rows) == sum(prop.rules_of(a) is not None for a in prop.catalogue()["accounts"])
    assert all(0 <= x["pass"] <= 1 and 0 <= x["paid"] <= 1 for x in rows)


def test_wrong_rules():
    for bad in ({"drawdown": "x"}, {"max_loss": 0}, {"targets": (0.1, 0)}, {"targets": (0.1,) * 5}):
        with pytest.raises(ValueError):
            Rules(**bad)


def test_generator_and_simulator_agree(bars):
    """The rate of a generated row is the one the simulator gives for the same strategy, market, rules and risk."""
    from dataclasses import replace

    cache, account, costs = Cache(demo("PROP", "1h", 6000)), Account(cash=50_000, risk=0.007, max_leverage=3), Costs(3, 2, 1)
    rules = prop.rules_of(next(a for a in prop.catalogue()["accounts"] if a["id"] == "ftmo_2step_100k"))
    found = prop.search(generate(60, 1), cache, rules, costs, account)["rows"]
    for x in found[:15]:
        r = run(x["spec"], cache, costs, replace(account, risk=x["risk"], allocation=x["allocation"]))
        seen, unseen = prop.challenge(r, rules, part="past"), prop.challenge(r, rules, part="unseen")
        assert (x["past"], x["unseen"], x["paid"], x["expected"]) == (seen["pass"], unseen["pass"], unseen["paid"], unseen["expected"])
        assert prop.sizes({1.0: r}, rules, part="unseen")[0]["pass"] == x["unseen"]
        assert x["trades"] == len(r.trades)


def test_comparison_and_simulator_agree(cache):
    r = sized(library()[300], cache)
    row = next(x for x in prop.compare(r) if x["id"] == "ftmo_2step_100k")
    rules = prop.rules_of(next(a for a in prop.catalogue()["accounts"] if a["id"] == row["id"]))
    assert next(s for s in prop.sizes(r, rules) if s["scale"] == row["scale"])["pass"] == row["pass"]


def test_parts_of_the_history():
    d = flat(np.arange(100) / 1e4)
    assert len(prop.cut(d, "past").ret) == 70 and prop.cut(d, "unseen").ret[0] == d.ret[70] and prop.cut(d, "all") is d
    with pytest.raises(ValueError):
        prop.cut(d, "x")
