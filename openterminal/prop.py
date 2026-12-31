"""Prop-firm accounts: their published rules, and a simulation of what a strategy does under them.

An account goes through its evaluation phases one after the other, each from a fresh balance, then trades the funded account
until the first withdrawal. Days are the strategy's own days, replayed in random blocks. Rules are fractions of the account size.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit

from .engine import Account, Costs, Result
from .indicators import Cache
from .strategy import run

LIMIT = 250   # trading days given to a phase that has no time limit
WISH = 0.01   # a withdrawal is asked for once it reaches this share of the account, or the cap of the firm
BLOCK = 5
SCALES = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4])
STATIC, END_OF_DAY, REAL_TIME = 0, 1, 2
DRAWDOWN = {"static": STATIC, "trailing_eod": END_OF_DAY, "trailing_intraday": REAL_TIME}
LOST_DAY, LOST_TOTAL, TOO_LONG, PASSED = 1, 2, 3, 4


@dataclass(frozen=True)
class Rules:
    """Zero means "no such rule". An empty list of targets is an account funded from the first day."""
    targets: tuple[float, ...] = (0.10, 0.05)
    max_loss: float = 0.10
    drawdown: str = "static"
    drawdown_funded: str = ""          # empty: the same one
    lock: float | None = None          # a trailing floor stops rising at this level above the start
    lock_funded: float | None = None
    daily_loss: float = 0.05
    daily_ends_account: bool = True    # False: trading stops until the next day, the account survives
    min_days: int = 4
    max_days: int = 0
    consistency: float = 0             # largest share of the profit one day may weigh
    consistency_funded: float = 0
    payout_days: int = 0               # calendar days before the first withdrawal
    payout_traded_days: int = 0
    payout_winning_days: int = 0
    payout_day_profit: float = 0
    payout_profit: float = 0
    payout_minimum: float = 0
    payout_cap: float = 0
    payout_part: float = 1
    payout_buffer: float = 0
    share: float = 0.8
    price: float = 0
    monthly: bool = False
    activation: float = 0
    refunded: bool = False

    def __post_init__(self):
        if self.drawdown not in DRAWDOWN or self.drawdown_funded not in ("", *DRAWDOWN):
            raise ValueError("unknown kind of drawdown")
        if self.max_loss <= 0 or any(t <= 0 for t in self.targets):
            raise ValueError("the target and the maximum loss must be positive")
        if len(self.targets) > 4:
            raise ValueError("at most 4 phases")


@lru_cache(1)
def catalogue() -> dict:
    """Accounts sold by the firms, with the day the rules were read. A null is a rule the firm did not publish."""
    return json.loads((Path(__file__).parent / "prop_firms.json").read_text(encoding="utf-8"))


def rules_of(a: dict) -> Rules | None:
    """Rules of one account of the catalogue, or None when what decides the result is not published."""
    if not a["max_loss"] or a["drawdown"] not in DRAWDOWN or not a["size"] or (not a["targets"] and not a["funded"]) or None in a["targets"]:
        return None
    p, size = a["payout"], a["size"]

    def money(v):
        return (v or 0) / size
    return Rules(targets=tuple(a["targets"]), max_loss=a["max_loss"], drawdown=a["drawdown"], drawdown_funded=a["drawdown_funded"] or "",
                 lock=a["lock"], lock_funded=a["lock_funded"], daily_loss=a["daily_loss"] or 0,
                 daily_ends_account=a["daily_ends_account"], min_days=a["min_days"] or 0, max_days=a["max_days"] or 0, consistency=a["consistency"] or 0,
                 consistency_funded=a["consistency_funded"] or 0, payout_days=p["days"] or 0, payout_traded_days=p["traded_days"] or 0, payout_winning_days=p["winning_days"] or 0,
                 payout_day_profit=money(p["day_profit"]), payout_profit=p["profit"] or 0, payout_minimum=money(p["minimum"]), payout_cap=money(p["cap"]),
                 payout_part=p["part"] or 1, payout_buffer=money(p["buffer"]), share=a["share"] or 0, price=money(a["price"]), monthly=a["monthly"],
                 activation=money(a["activation"]), refunded=a["refunded"])


# ---------------------------------------------------------------- the days of the strategy

class Days(NamedTuple):
    """One value per day, as a share of the equity at its start."""
    ret: np.ndarray      # at the close
    low: np.ndarray      # worst point, 0 or less
    high: np.ndarray     # best point, 0 or more
    drop: np.ndarray     # largest fall from a peak of the same day
    traded: np.ndarray   # 1 when a trade was opened: holding one does not count as a trading day


@njit(cache=True)
def _falls(eq, worst, best, day):
    """How far each bar falls from the highest point its day had reached before it."""
    out, peak = np.empty(len(eq)), 0.0
    for i in range(len(eq)):
        before = eq[i - 1] if i else eq[0]
        peak = before if i == 0 or day[i] != day[i - 1] else max(peak, before, best[i - 1])
        out[i] = peak - worst[i]
    return out


def daily(result: Result | tuple[Days, float]) -> tuple[Days, float]:
    """The days, and how many calendar days one of them lasts on average. Days already made are given back."""
    if isinstance(result, tuple):
        return result
    day = pd.DatetimeIndex(result.timestamps).as_unit("s").asi8 // 86400
    eq, worst, best = (np.asarray(x, "float64") for x in (result.equity, result.worst, result.equity if result.best is None else result.best))
    first = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])  # where each day starts
    drop = _falls(eq, worst, best, day)
    used = np.zeros(len(eq))
    used[result.trades[:, 0].astype(int)] = 1.0
    f = {"close": eq[np.r_[first[1:], len(eq)] - 1], "worst": np.minimum.reduceat(worst, first), "best": np.maximum.reduceat(best, first), "drop": np.maximum.reduceat(drop, first),
         "used": np.maximum.reduceat(used, first)}
    start = np.r_[eq[0], f["close"][:-1]]
    ok = start > 0
    s = start[ok]
    x = {k: v[ok] for k, v in f.items()}
    days = Days(x["close"] / s - 1, np.minimum(x["worst"], s) / s - 1, np.maximum(x["best"], s) / s - 1, np.maximum(x["drop"], 0) / s, x["used"])
    span = (result.timestamps.iloc[-1] - result.timestamps.iloc[0]).total_seconds() / 86400
    return days, max(1.0, span / max(1, len(first) - 1))


# ---------------------------------------------------------------- one account, day by day

@njit(cache=True)
def _phase(days, order, at, scale, target, max_loss, kind, lock, limit, end, min_days, max_days, steady, pay, calendar, trace, shown):
    """Plays one phase. target 0 = funded account, played until the first withdrawal. Returns (state, days used, amount)."""
    ret, low, high, drop, traded = days
    eq = peak = 1.0
    seen = wins = 0
    top = 0.0
    for d in range(max_days):
        j = order[(at + d) % len(order)]
        base = eq
        floor = 1 - max_loss if kind == 0 else min(peak - max_loss, 1 + lock)
        down = base * (1 + low[j] * scale)
        state = 0
        stopped = False
        if limit > 0 and base - down >= limit and base - limit > floor:
            if end:
                state = 1
            else:
                stopped = True
            eq = base - limit
        elif down <= floor:
            state = 2
            eq = floor
        elif kind == 2:  # the floor follows the best point reached during the day
            inside = max(peak, base * (1 + high[j] * scale))
            new = min(inside - max_loss, 1 + lock)
            after = base * (1 + ret[j] * scale)
            if after <= new or (inside - max_loss <= 1 + lock and base * drop[j] * scale >= max_loss):
                state = 2
                eq = new
            else:
                eq = after
                peak = inside
        else:
            eq = base * (1 + ret[j] * scale)
        if shown + d < len(trace):
            trace[shown + d] = eq
        if state:
            return state, d + 1, 0.0
        peak = max(peak, eq)
        gain = eq - base
        top = max(top, gain)
        seen += 1 if traded[j] or stopped else 0
        profit = eq - 1
        level = steady == 0 or top <= steady * profit
        if target > 0:
            if profit >= target - 1e-12 and seen >= min_days and level:
                return 4, d + 1, 0.0
        else:
            wins += 1 if gain > 0 and gain >= pay[3] else 0
            if profit > 0 and profit >= pay[4] and (d + 1) * calendar >= pay[0] and seen >= pay[1] and wins >= pay[2] and level:
                amount = (profit - pay[8]) * pay[7]
                if pay[6] > 0:
                    amount = min(amount, pay[6])
                if amount > 0 and amount >= pay[5]:
                    return 4, d + 1, amount
    return 3, max_days, 0.0


@njit(cache=True)
def _play(days, scales, targets, max_loss, kind, kind_funded, lock, lock_funded, limit, end, min_days, max_days, steady, steady_funded, pay, calendar, paths, block, seed, trace):
    """Several position sizes on the same draws. Per size and path: state of the challenge, days to its end, state of the funded account, its days, amount."""
    np.random.seed(seed)
    n, k = len(days[0]), len(targets)
    out = np.zeros((len(scales), paths, 6))
    order = np.empty(((k + 1) * max(max_days, 250) // block + 1) * block, np.int64)
    empty = np.empty(0)
    for p in range(paths):
        for b in range(len(order) // block):
            s = np.random.randint(0, n)
            for i in range(block):
                order[b * block + i] = (s + i) % n
        for z in range(len(scales)):
            line = trace[p] if z == 0 and p < len(trace) else empty
            at, state, phase = 0, 4, 0
            for phase in range(k):
                state, used, _ = _phase(days, order, at, scales[z], targets[phase], max_loss, kind, lock, limit, end, min_days, max_days, steady, pay, calendar, line, at)
                at += used
                if state != 4:
                    break
            out[z, p, 0], out[z, p, 1], out[z, p, 5] = state, at, phase
            if state == 4:
                a, b, amount = _phase(days, order, at, scales[z], 0.0, max_loss, kind_funded, lock_funded, limit, end, 0, 250, steady_funded, pay, calendar, empty if k else line, 0)
                out[z, p, 2], out[z, p, 3], out[z, p, 4] = a, b, amount
    return out


def play(days: Days, rules: Rules, scales, paths: int, seed: int = 0, calendar: float = 1.4, drawn: int = 0) -> tuple[np.ndarray, np.ndarray]:
    def level(v):
        return np.inf if v is None else float(v)
    limit = rules.max_days or LIMIT
    pay = np.array([rules.payout_days, rules.payout_traded_days, rules.payout_winning_days, rules.payout_day_profit, rules.payout_profit,
                    max(rules.payout_minimum, min(WISH, rules.payout_cap or WISH)),
                    rules.payout_cap, rules.payout_part, rules.payout_buffer], "float64")
    trace = np.full((drawn, limit * max(1, len(rules.targets))), np.nan)
    out = _play(tuple(np.ascontiguousarray(x, "float64") for x in days), np.asarray(scales, "float64"), np.array(rules.targets, "float64"), rules.max_loss, DRAWDOWN[rules.drawdown],
                DRAWDOWN[rules.drawdown_funded or rules.drawdown],
                level(rules.lock), level(rules.lock if rules.lock_funded is None else rules.lock_funded), rules.daily_loss, rules.daily_ends_account, rules.min_days, limit,
                rules.consistency, rules.consistency_funded, pay, calendar, paths, BLOCK, seed, trace)
    return out, trace


def goal(out: np.ndarray, rules: Rules) -> np.ndarray:
    """What the trader is after, per size and path: the challenge passed, or the first withdrawal when there is no challenge."""
    return out[..., 0] == PASSED if rules.targets else out[..., 2] == PASSED


def rates(days: Days, rules: Rules, scales=SCALES, paths: int = 400, seed: int = 0, calendar: float = 1.4) -> np.ndarray:
    return goal(play(days, rules, scales, paths, seed, calendar)[0], rules).mean(axis=1)


def luck(rules: Rules) -> float:
    """Chance to reach every target with a coin flip: no cost, no time limit, no daily rule. None of it counts the withdrawal."""
    loss, p = rules.max_loss, 1.0
    for t in rules.targets:
        if rules.drawdown == "static":
            p *= loss / (loss + t)
        elif rules.lock is None or t <= rules.lock + loss:
            p *= np.exp(-t / loss)
        else:  # once the floor is locked, it is a fixed one
            p *= np.exp(-(rules.lock + loss) / loss) * loss / (t - rules.lock)
    return float(p)


def bill(out: np.ndarray, rules: Rules, calendar: float) -> np.ndarray:
    """What each account costs: the price, once or every month until the challenge ends, and the activation if it is passed."""
    months = np.maximum(1, np.ceil(out[..., 1] * calendar / 30.4)) if rules.monthly and rules.targets else 1
    paid = out[..., 2] == PASSED
    return rules.price * months * (1 - (paid if rules.refunded else 0)) + rules.activation * (out[..., 0] == PASSED)


SHARE = 0.7   # days a search may look at; the rest only judges
PATHS = 4000  # accounts played for every rate that is shown, always with the same draws: two screens cannot disagree
PARTS = ("all", "past", "unseen")


def cut(days: Days, part: str) -> Days:
    """The days that are replayed: all of them, the first 70% or the last 30%."""
    if part not in PARTS:
        raise ValueError("unknown part of the history")
    k = int(len(days.ret) * SHARE)
    return days if part == "all" else Days(*(x[:k] if part == "past" else x[k:] for x in days))


def challenge(result: Result | tuple[Days, float], rules: Rules = Rules(), paths: int = PATHS, scale: float = 1.0, seed: int = 0, part: str = "all", sample: bool = True) -> dict:
    days, calendar = daily(result)
    days = cut(days, part)
    if len(days.ret) < 30:
        raise ValueError("at least 30 days of history are needed")
    if scale <= 0:
        raise ValueError("the size must be positive")
    out, trace = play(days, rules, [scale], paths, seed, calendar, 140)
    o, won = out[0], goal(out, rules)[0]
    funded, state, paid = o[:, 0] == PASSED, o[:, 0] if rules.targets else o[:, 2], o[:, 2] == PASSED
    p, cost, income = float(won.mean()), bill(out, rules, calendar)[0], o[:, 4] * rules.share
    when = o[:, 1] if rules.targets else o[:, 3]
    return {"pass": p, "error": float(1.96 * np.sqrt(p * (1 - p) / paths)), "daily_loss": float((state == LOST_DAY).mean()), "total_loss": float((state == LOST_TOTAL).mean()),
            "timeout": float((state == TOO_LONG).mean()), "median_days": float(np.median(when[won])) if p else None, "days_of_history": len(days.ret), "paths": paths,
            "phases": [float(((o[:, 5] > k) | funded).mean()) for k in range(len(rules.targets))], "luck": luck(rules) if rules.targets else None,
            "paid": float(paid.mean()), "first_payout": float(income[paid].mean()) if paid.any() else None, "cost": float(cost.mean()), "expected": float(income.mean() - cost.mean()),
            "limit": rules.max_days or LIMIT,
            "sample": [{"state": int(s), "equity": [1.0, *(round(float(v), 5) for v in row if np.isfinite(v))]} for s, row in zip(state, trace, strict=False)] if sample else []}


def resized(account: Account, scale: float) -> Account:
    """The same account with larger or smaller positions, with a stop or without. The leverage cap stays."""
    return replace(account, risk=min(1.0, account.risk * scale), allocation=account.allocation * scale)


Sized = Mapping[float, Result | tuple[Days, float]]


def play_sizes(runs: Sized, rules: Rules, paths: int, seed: int, part: str = "all") -> tuple[np.ndarray, float]:
    """Every size replayed from its own backtest: doubling the days of a small one would forget the leverage cap."""
    got = [daily(r) for r in runs.values()]
    return np.concatenate([play(cut(d, part), rules, [1.0], paths, seed, calendar)[0] for d, calendar in got]), got[0][1]


def sizes(runs: Sized, rules: Rules, paths: int = PATHS, seed: int = 0, part: str = "all") -> list[dict]:
    """`runs`: the backtest at each size, see `resized`."""
    scales = list(runs)
    out, calendar = play_sizes(runs, rules, paths, seed, part)
    won, net = goal(out, rules).mean(axis=1), (out[..., 4] * rules.share).mean(axis=1) - bill(out, rules, calendar).mean(axis=1)
    side = 0 if rules.targets else 2
    return [{"scale": float(s), "pass": float(won[i]), "daily_loss": float((out[i, :, side] == LOST_DAY).mean()), "total_loss": float((out[i, :, side] == LOST_TOTAL).mean()),
             "paid": float((out[i, :, 2] == PASSED).mean()), "expected": float(net[i])} for i, s in enumerate(scales)]


def compare(runs: Sized, paths: int = 600, seed: int = 1, shown: int = PATHS, tell: Callable | None = None) -> list[dict]:
    """The same strategy in every account of the catalogue, at the size that passes most often."""
    runs, scales = {s: daily(r) for s, r in runs.items()}, list(runs)
    if len(runs[1.0][0].ret) < 30:
        raise ValueError("at least 30 days of history are needed")
    rows = []
    for i, a in enumerate(catalogue()["accounts"]):
        rules = rules_of(a)
        if tell:
            tell(i + 1)
        if rules is None:
            continue
        out, calendar = play_sizes(runs, rules, paths, seed)
        won = goal(out, rules).mean(axis=1)
        z = int(np.argmax(won))
        fresh, _ = play_sizes({scales[z]: runs[scales[z]]}, rules, shown, 0)  # other draws: the best of eight is flattered by its own. The same ones as `challenge`
        income, cost = fresh[0, :, 4] * rules.share, bill(fresh, rules, calendar)[0]
        rows.append({"id": a["id"], "scale": float(scales[z]), "pass": float(goal(fresh, rules).mean()), "paid": float((fresh[0, :, 2] == PASSED).mean()),
                     "luck": luck(rules) if rules.targets else None, "cost": float(cost.mean() * a["size"]) if a["price"] else None,
                     "expected": float((income.mean() - cost.mean()) * a["size"]) if a["price"] and a["share"] else None})
    return rows


# ---------------------------------------------------------------- search

def search(specs: list[dict], cache: Cache, rules: Rules = Rules(), costs: Costs = Costs(), account: Account = Account(), keep: int = 50, tell: Callable | None = None) -> dict:
    """Position size and ranking are decided on the first 70% of the days. The rate shown comes from the last 30%, never used to choose."""
    say = tell or (lambda *a, **k: None)
    rows, history, few, best = [], 0, 0, -1.0
    chance = luck(rules) if rules.targets else 0.0
    say(0, stage="test", log=("rules", {"targets": list(rules.targets), "max_loss": rules.max_loss, "drawdown": rules.drawdown, "luck": chance if rules.targets else None}))
    say(0, log=("start", {"count": len(specs), "bars": len(cache.df)}))
    for i, s in enumerate(specs):
        r = run(s, cache, costs, account)
        days, calendar = daily(r)
        n = len(days.ret)
        history = max(history, n)
        k = int(n * SHARE)
        if n - k < 40:
            if len(r.equity) and r.equity[-1] > 0:
                raise ValueError(f"only {n} days of prices: at least 134 are needed to judge on unseen days. Take a larger timeframe")
            say(i + 1, rate=-1.0)
            continue
        if len(r.trades) < 30:
            few += 1
            say(i + 1, rate=-1.0)
            continue
        past = rates(Days(*(x[:k] for x in days)), rules, calendar=calendar)
        z = int(np.argmax(past))
        out, line = play(Days(*(x[:k] for x in days)), rules, SCALES[z:z + 1], 1, i, calendar, 1)
        state, points = int(out[0, 0, 0] if rules.targets else out[0, 0, 2]), line[0][np.isfinite(line[0])]
        step = max(1, len(points) // 48)
        shape = [1.0, *points[::step].round(4).tolist(), *points[-1:].round(4).tolist()]
        say(i + 1, rate=float(past[z]), path={"n": i, "state": state, "days": len(points), "line": shape})
        if past[z] > best:
            best = float(past[z])
            say(i + 1, log=("best", {"name": s["name"], "rate": best, "risk": float(SCALES[z] * account.risk)}))
        if (i + 1) % max(50, len(specs) // 10) == 0:
            say(i + 1, log=("done", {"n": i + 1, "count": len(specs), "kept": len(rows) + 1, "few": few}))
        rows.append({"id": s["id"], "name": s["name"], "spec": s, "scale": float(SCALES[z]), "past": float(past[z]),
                     "risk": resized(account, SCALES[z]).risk, "allocation": resized(account, SCALES[z]).allocation,
                     "trades": len(r.trades), "total_return": r.metrics["total_return"], "days": n})
        unseen = Days(*(x[k:] for x in days))
        rows[-1]["unseen"] = float(rates(unseen, rules, SCALES[z:z + 1], seed=1, calendar=calendar)[0])
    rows.sort(key=lambda r: -r["past"])
    top = rows[:keep]
    say(len(specs), stage="check", log=("sorted", {"kept": len(rows), "few": few, "top": len(top)}))
    for r in top:  # the risk is really set in the engine, then the very function of the other screen answers
        real = run(r["spec"], cache, costs, resized(account, r["scale"]))
        r["past"] = challenge(real, rules, part="past", sample=False)["pass"]
        x = challenge(real, rules, part="unseen", sample=False)
        r["unseen"], r["paid"], r["expected"] = x["pass"], x["paid"], x["expected"]
        r["trades"], r["total_return"] = len(real.trades), real.metrics["total_return"]
    top.sort(key=lambda r: -r["past"])

    def mean(x, key):
        return float(np.mean([r[key] for r in x])) if x else None
    result = {"tested": len(specs), "eligible": len(rows), "days": history, "unseen_days": history - int(history * SHARE), "luck": chance if rules.targets else None,
              "all_unseen": mean(rows, "unseen"), "top_past": mean(top, "past"), "top_unseen": mean(top, "unseen"), "rows": top, "rules": asdict(rules),
              "spread": np.histogram([r["unseen"] for r in rows], bins=20, range=(0, 1))[0].tolist()}
    say(len(specs), log=("end", {"past": result["top_past"], "unseen": result["top_unseen"], "days": result["unseen_days"]}))
    return result
