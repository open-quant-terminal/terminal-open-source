"""The settings of a prop account, tuned one at a time: position size, shape of the strategy, size once funded, withdrawals.

Every setting is chosen on the first part of the learned days and must prove itself on the rest, on many redrawn histories.
What is not proven is not kept: the original stays. The simulator of `prop` plays the challenge, unchanged; this module only
adds what comes after it, the life of the funded account over a year.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np
from numba import njit

from . import prop
from .optimize import apply, tunables
from .prop import BLOCK, DRAWDOWN, PASSED, WISH, Days, Rules
from .strategy import spec_id, validate
from .team import Mix, Seat, alone

GOALS = ("pass", "fast", "money")
SIZES = (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)
TAKE, LEAVE = (1.0, 0.75, 0.5), (0.0, 0.01, 0.02, 0.03)  # share of the profit withdrawn, profit always left on the account
FAST = 60       # calendar days: "quickly" means funded within two months
YEAR = 365
CHOOSE = 0.7    # share of the learned days a setting is chosen on
FEWEST = 120    # learned days under which nothing can be proven
DRAWS, LIVES = 60, 400  # histories redrawn to judge a setting, accounts played on each
SURE = 0.05     # a gain is proven when the other 95% of the histories show it
STRETCH = 10    # days kept together when a history is redrawn


@dataclass(frozen=True)
class Plan:
    shape: str = "same"
    challenge: float = 1.0   # size of the positions before the account is funded
    funded: float = 1.0      # and after
    take: float = 1.0
    leave: float = 0.0


# ---------------------------------------------------------------- the funded account, over a year

@njit(cache=True)
def _lives(days, max_loss, kind, lock, limit, end, steady, pay, calendar, take, leave, horizon, length, paths, block, seed):
    """Same days, same floor and same conditions as the first withdrawal in `prop`, then the account goes on. Per account: withdrawn, how many times, day of the first, alive."""
    np.random.seed(seed)
    ret, low, high, drop, traded = days
    n = len(ret)
    out = np.zeros((paths, 4))
    order = np.empty((length // block + 1) * block, np.int64)
    for p in range(paths):
        for b in range(len(order) // block):
            s = np.random.randint(0, n)
            for i in range(block):
                order[b * block + i] = (s + i) % n
        eq = peak = start = 1.0
        kept = False  # after a withdrawal a trailing floor goes straight to the level where it locks: the hardest of the rules in use
        seen = wins = since = 0
        top = 0.0
        out[p, 3] = 1.0
        for d in range(horizon):
            j = order[d % len(order)]
            base = eq
            floor = 1 - max_loss if kind == 0 else 1 + lock if kept else min(peak - max_loss, 1 + lock)
            down = base * (1 + low[j])
            dead = stopped = False
            if limit > 0 and base - down >= limit and base - limit > floor:
                dead, stopped = end, not end
                eq = base - limit
            elif down <= floor:
                dead = True
            elif kind == 2:
                inside = max(peak, base * (1 + high[j]))
                after = base * (1 + ret[j])
                if after <= (1 + lock if kept else min(inside - max_loss, 1 + lock)) or (not kept and inside - max_loss <= 1 + lock and base * drop[j] >= max_loss):
                    dead = True
                else:
                    eq, peak = after, inside
            else:
                eq = base * (1 + ret[j])
            if dead:
                out[p, 3] = 0.0
                break
            peak = max(peak, eq)
            gain, since = eq - base, since + 1
            top = max(top, gain)
            seen += 1 if traded[j] or stopped else 0
            wins += 1 if gain > 0 and gain >= pay[3] else 0
            profit, made = eq - 1, eq - start
            if profit > 0 and profit >= pay[4] and since * calendar >= pay[0] and seen >= pay[1] and wins >= pay[2] and (steady == 0 or top <= steady * made):
                amount = (profit - max(pay[8], leave)) * pay[7] * take
                if pay[6] > 0:
                    amount = min(amount, pay[6])
                if amount > 0 and amount >= pay[5]:
                    out[p, 0] += amount
                    out[p, 1] += 1
                    if out[p, 1] == 1:
                        out[p, 2] = d + 1
                    eq -= amount
                    start, seen, wins, since, top = eq, 0, 0, 0, 0.0
                    kept = kind != 0 and lock < np.inf
                    if eq <= (1 - max_loss if kind == 0 else 1 + lock if kept else peak - max_loss):  # nothing left above the floor: the money is out, the account is over
                        out[p, 3] = 0.0
                        break
    return out


def lives(days: Days, rules: Rules, calendar: float, take: float = 1.0, leave: float = 0.0, paths: int = 1000, seed: int = 0, horizon: int | None = None, length: int | None = None) -> np.ndarray:
    horizon = horizon or max(1, int(YEAR / calendar))
    lock = rules.lock if rules.lock_funded is None else rules.lock_funded
    pay = np.array([rules.payout_days, rules.payout_traded_days, rules.payout_winning_days, rules.payout_day_profit, rules.payout_profit,
                    max(rules.payout_minimum, min(WISH, rules.payout_cap or WISH)), rules.payout_cap, rules.payout_part, rules.payout_buffer], "float64")
    return _lives(tuple(np.ascontiguousarray(x, "float64") for x in days), rules.max_loss, DRAWDOWN[rules.drawdown_funded or rules.drawdown], np.inf if lock is None else float(lock),
                  rules.daily_loss, rules.daily_ends_account, rules.consistency_funded, pay, calendar, take, leave, horizon, length or horizon, paths, BLOCK, seed)


# ---------------------------------------------------------------- one plan, measured

def measure(before: Days, after: Days, rules: Rules, calendar: float, take: float, leave: float, paths: int, seed: int) -> dict:
    """`before`, `after`: the days at the size of the challenge, and at the size of the funded account."""
    out = prop.play(before, rules, [1.0], paths, seed, calendar)[0][0]
    won = out[:, 0] == PASSED
    life = lives(after, rules, calendar, take, leave, paths, seed + 1)
    rate, paid = float(won.mean()), float((life[:, 1] > 0).mean())
    months = np.maximum(1, np.ceil(out[:, 1] * calendar / 30.4)).mean() if rules.monthly and rules.targets else 1.0
    cost = rules.price * months * (1 - (rate * paid if rules.refunded else 0)) + rules.activation * rate
    earned = float(life[:, 0].mean()) * rules.share
    return {"pass": rate, "fast": float((won & (out[:, 1] * calendar <= FAST)).mean()), "days": float(np.median(out[won, 1]) * calendar) if won.any() and rules.targets else None,
            "money": float(rate * earned - cost), "earned": earned, "cost": float(cost), "withdrawals": float(life[:, 1].mean()), "paid": rate * paid, "alive": float(life[:, 3].mean())}


def redraw(n: int, rng: np.random.Generator) -> np.ndarray:
    """Another history made of the same days, in stretches."""
    at = rng.integers(0, n, n // STRETCH + 1)
    return ((at[:, None] + np.arange(STRETCH)) % n).ravel()[:n]


def judge(old: tuple, new: tuple, rules: Rules, calendar: float, key: str, seed: int = 0) -> dict:
    """The gain of `new` over `old`, both (before, after, take, leave), on the same redrawn histories and the same accounts."""
    rng, gains = np.random.default_rng(seed), []
    n = len(old[0].ret)
    for r in range(DRAWS):
        i = redraw(n, rng)
        a, b = (measure(Days(*(v[i] for v in x[0])), Days(*(v[i] for v in x[1])), rules, calendar, x[2], x[3], LIVES, seed + r)[key] for x in (old, new))
        gains.append(b - a)
    low, high, mean = float(np.quantile(gains, SURE)), float(np.quantile(gains, 1 - SURE)), float(np.mean(gains))
    return {"gain": mean, "low": low, "high": high, "verdict": "good" if low > 0 else "doubt" if mean > 0 else "fail"}


# ---------------------------------------------------------------- the shapes worth trying

def shapes(mix: Mix) -> dict[str, Mix]:
    """Wider stops for everyone, and for a strategy alone the same account split between neighbouring settings."""
    out = {"same": mix}
    specs = [s.spec for s in mix.seats]

    def swap(new: list[dict]) -> tuple[Seat, ...]:
        return tuple(replace(s, spec=x, kept={}) for s, x in zip(mix.seats, new, strict=True))
    if all(s.get("sl_atr") for s in specs):
        for name, k in (("wide", 1.5), ("wider", 2.0)):
            out[name] = Mix(swap([{**{a: b for a, b in s.items() if a != "id"}, "sl_atr": min(100.0, round(s["sl_atr"] * k, 4))} for s in specs]), mix.sizes)
    if len(mix.seats) == 1:
        seat, seen = mix.seats[0], {spec_id(specs[0])}
        params, near = [p for p in tunables(specs[0]) if p.label not in ("sl_atr", "tp_atr")], [seat]
        for k in (0.8, 0.9, 1.1, 1.2):
            values = []
            for p in params:
                node = specs[0]
                for step in p.paths[0]:
                    node = node.get(step, {}) if isinstance(node, dict) else node[step]
                v = (node if not isinstance(node, dict) else float(p.label.rsplit("(", 1)[1].rstrip(")"))) * k
                values.append(int(min(max(round(v), p.low), p.high)) if p.integer else round(min(max(v, p.low), p.high), 4))
            new = apply(specs[0], params, values)
            if params and spec_id(new) not in seen:
                try:
                    validate(new)
                except ValueError:
                    continue
                seen.add(spec_id(new))
                near.append(replace(seat, spec={**new, "name": f"{seat.name} ×{k:g}"}, name=f"{seat.name} ×{k:g}", kept={}))
        if len(near) >= 4:
            out["around"] = Mix(tuple(near), tuple(1 / len(near) for _ in near))
    return out


# ---------------------------------------------------------------- the whole search

class Desk:
    """The days of every shape at every size, each played by the backtest engine the first time it is asked for."""

    def __init__(self, mix: Mix, tell: Callable):
        self.shapes, self.tell, self.known, self.calendar, self.done = shapes(mix), tell, {}, 1.4, 0

    def days(self, shape: str, size: float, opened: bool = False) -> Days:
        k = (shape, size, opened)
        if k not in self.known:
            d, calendar = prop.daily(self.shapes[shape].result(size, opened))
            if not self.known:
                self.calendar = calendar
            self.known[k] = d
            self.done += 1
            self.tell(self.done, live={"shape": shape})
        return self.known[k]


def steps(mix: Mix) -> int:
    return len(shapes(mix)) * len(SIZES) + 8


def search(mix: Mix, rules: Rules, goal: str = "pass", opened: bool = False, rivals: dict[str, Rules] | None = None, tell: Callable | None = None) -> dict:
    """`rivals`: other accounts to try the final settings on. `opened`: also measure on the days kept aside, which never choose anything."""
    if goal not in GOALS:
        raise ValueError("unknown goal")
    tell = tell or (lambda *a, **k: None)
    if not rules.targets and goal != "money":
        goal = "money"  # a funded account has nothing to pass
    tell(0, stage="play")
    desk = Desk(mix, tell)
    n = len(desk.days("same", 1.0).ret)
    if n < FEWEST:
        raise ValueError(f"Il faut au moins {FEWEST} jours de prix avant la période jamais vue. Ici il y en a {n}.")
    k, c = int(n * CHOOSE), desk.calendar

    def cut(d: Days, late: bool) -> Days:
        return Days(*(x[k:n] if late else x[:k] for x in d))

    def pair(p: Plan, late: bool) -> tuple:
        return cut(desk.days(p.shape, p.challenge), late), cut(desk.days(p.shape, p.funded), late), p.take, p.leave

    def score(p: Plan, key: str) -> tuple[float, float]:
        a, b, take, leave = pair(p, False)
        m = measure(a, b, rules, c, take, leave, 1500, 7)
        return m[key], m["pass"]  # equal on the goal: the safer one
    plan, moves = Plan(), []

    def attempt(name: str, options: list[Plan], key: str) -> None:
        nonlocal plan
        best = max(options, key=lambda p: score(p, key))
        if best == plan or score(best, key) <= score(plan, key):
            moves.append({"name": name, "key": key, "verdict": "same", "from": asdict(plan), "to": asdict(plan), "gain": 0.0, "low": 0.0, "high": 0.0})
            return
        v = judge(pair(plan, True), pair(best, True), rules, c, key, len(moves))
        moves.append({"name": name, "key": key, **v, "from": asdict(plan), "to": asdict(best)})
        if v["verdict"] == "good":
            plan = best
    if rules.targets:
        attempt("challenge", [replace(plan, challenge=s) for s in SIZES], goal)
    own = "challenge" if rules.targets else "funded"
    attempt("shape", [plan, *(replace(plan, shape=x, **{own: s}) for x in desk.shapes if x != plan.shape for s in SIZES)], goal)
    tell(desk.done, stage="judge")
    attempt("funded", [replace(plan, funded=s) for s in SIZES], "money")
    attempt("withdraw", [replace(plan, take=t, leave=x) for t in TAKE for x in LEAVE], "money")

    def shown(p: Plan, part: str) -> dict:
        wide = part == "unseen"
        a, b = (desk.days(p.shape, s, wide) for s in (p.challenge, p.funded))
        a, b = ((Days(*(x[n:] for x in d)) if wide else Days(*(x[:n] for x in d)) if part == "learned" else cut(d, True)) for d in (a, b))
        if len(a.ret) < 30:
            return {}
        m = measure(a, b, rules, c, p.take, p.leave, prop.PATHS, 0)
        # the same days without what they earn on average
        flat = [Days(d.ret - d.ret.mean(), np.minimum(d.low - d.ret.mean(), 0), np.maximum(d.high - d.ret.mean(), 0), d.drop, d.traded) for d in (a, b)]
        blind = measure(*flat, rules, c, p.take, p.leave, prop.PATHS, 0)
        return {**m, "luck": blind["pass"], "luck_money": blind["money"], "sample_days": len(a.ret)}
    first, parts = Plan(), ["learned", "check"]
    if opened:
        parts.append("unseen")
    tell(desk.done, stage="measure")
    result = {"goal": goal, "days": n, "chosen_on": k, "checked_on": n - k, "moves": moves, "plan": asdict(plan), "kept": plan != first, "fast_days": FAST,
              "before": {x: shown(first, x) or None for x in parts}, "after": {x: shown(plan, x) or None for x in parts},
              "shapes": {x: [s.spec for s in m.seats] for x, m in desk.shapes.items()}, "rivals": []}
    if opened and result["after"]["unseen"] and plan != first:
        a, b = ((*(Days(*(x[n:] for x in desk.days(p.shape, s, True))) for s in (p.challenge, p.funded)), p.take, p.leave) for p in (first, plan))
        key = goal if (plan.shape, plan.challenge) != (first.shape, first.challenge) else "money"  # what comes after the challenge cannot change how often it is passed
        result["unseen"] = {"key": key, **judge(a, b, rules, c, key, 99)}
    if rivals:
        tell(desk.done, stage="rivals")
        result["rivals"] = elsewhere(desk, plan, rivals, goal, cut, c)
    return result


def elsewhere(desk: Desk, plan: Plan, rivals: dict[str, Rules], goal: str, cut: Callable, calendar: float) -> list[dict]:
    """The same strategy in the other accounts, each at the size that suits it, chosen on the first part and measured on the second."""
    rows = []
    early, late = ({s: cut(desk.days(plan.shape, s), x) for s in SIZES} for x in (False, True))
    for i, (name, rules) in enumerate(rivals.items()):
        if i % 10 == 0:
            desk.tell(desk.done)
        key = goal if rules.targets else "money"
        size = max(SIZES, key=lambda s: measure(early[s], early[plan.funded], rules, calendar, plan.take, plan.leave, 300, 3)[key]) if rules.targets else plan.funded
        past = measure(early[size], early[plan.funded], rules, calendar, plan.take, plan.leave, 600, 4)
        rows.append({"id": name, "size": size, "past": past[key], **measure(late[size], late[plan.funded], rules, calendar, plan.take, plan.leave, 2000, 5)})
    return sorted(rows, key=lambda r: -r["past"])


__all__ = ["alone", "search", "steps"]
