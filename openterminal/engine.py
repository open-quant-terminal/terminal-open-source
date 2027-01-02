"""Backtest engine.

Conventions, all on the pessimistic side:
- a decision taken at the close of bar i is executed at the open of bar i+1 (the engine does the shift,
  so a strategy cannot forget it);
- when stop and target are both inside one bar, the stop is assumed to be hit first;
- a gap through the stop fills at the open, not at the stop; a gap through the target fills at the target;
- spread, slippage and commission are paid on every fill, including the last one;
- a position kept overnight pays its nights on its value at the last close, at the rate of its side (see nights.py): it can also receive;
- after a stop or a target, the same side is traded again only on a new signal (target 2 or -2), never because the old one still holds;
- a stop that follows the price is moved at the close of a bar, with the extreme of that bar, and counts from the next one; a partial exit inside a bar that
  also touches the stop is ignored, the stop comes first;
- a position that empties the account inside a bar is closed at the price that empties it, exit costs included, or at the open if it gapped past.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from . import nights as overnight

REASONS = ("signal", "stop", "target", "end", "time", "trail")  # time: too many bars or the end of the hours; trail: a stop that had moved


@dataclass(frozen=True)
class Costs:
    spread_bps: float = 2.0
    slippage_bps: float = 1.0
    commission_bps: float = 1.0
    financing: float = 0.0  # percent per year of the position's value, paid for each night by both sides
    carry: str = ""         # the market rate on top of it, not the same for a buyer and a seller: see nights.py

    def fill(self) -> float:
        return (self.spread_bps / 2 + self.slippage_bps) / 1e4

    def free(self) -> bool:
        return self.fill() + self.commission_bps + self.financing == 0 and not self.carry

    def nights(self) -> bool:
        return bool(self.financing or self.carry)

    def times(self, fills: float, rest: float) -> Costs:
        """Dearer or cheaper: spread and slippage on one side, commission and the broker's margin on nights on the other. Market rates stay what they are."""
        return Costs(self.spread_bps * fills, self.slippage_bps * fills, self.commission_bps * rest, self.financing * rest, self.carry)


@dataclass(frozen=True)
class Account:
    cash: float = 10_000.0
    risk: float = 0.01        # share of equity lost if the stop is hit
    allocation: float = 1.0   # share of equity invested when there is no stop
    max_leverage: float = 5.0
    allow_short: bool = True


@njit(cache=True)
def _record(trades, k, first, last, side, entry, leave, size, pnl, why):
    t = trades[k]
    t[0], t[1], t[2], t[3] = first, last, side, entry
    t[4], t[5], t[6], t[7] = leave, size, pnl, why


@njit(cache=True)
def _run(o, h, low, c, target, sl, tp, cash, risk, alloc, max_lev, short_ok, fill, comm, nights):
    n = len(c)
    equity = np.empty(n)
    worst = np.empty(n)  # lowest point inside each bar, never above the close
    best = np.empty(n)   # highest point inside each bar; the high of a bar that hit its stop is ignored, its order is unknown
    position = np.zeros(n)
    trades = np.empty((n + 1, 8))
    k = 0
    pos = 0
    size = entry = stop = goal = fee_in = 0.0
    entry_i = 0
    blocked = 0
    equity[0] = worst[0] = best[0] = cash
    for i in range(1, n):
        if pos != 0:  # nights: share of the position's value paid between the last bar and this one, by a buyer then by a seller
            due = c[i - 1] * size * nights[0 if pos > 0 else 1, i]
            cash -= due
            fee_in += due
        want = target[i - 1]
        fresh = abs(want) == 2  # the entry signal has just appeared: it reopens the way in after a stop or a target
        want = np.sign(want)
        if want < 0 and not short_ok:
            want = 0
        if want != blocked or fresh:
            blocked = 0
        if pos != 0 and want != pos:
            px = o[i] * (1 - pos * fill)
            fee = px * size * comm
            pnl = (px - entry) * pos * size - fee
            cash += pnl
            _record(trades, k, entry_i, i, pos, entry, px, size, pnl - fee_in, 0)
            k += 1
            pos = 0
        if pos == 0 and want != 0 and blocked == 0 and cash > 0:
            px = o[i] * (1 + want * fill)
            d = sl[i - 1]
            if np.isnan(d):
                size = 0.0  # stop requested but not computable yet: no trade
            elif d > 0:
                size = cash * risk / d
            else:
                size = cash * alloc / px
            size = min(size, cash * max_lev / px)
            if size > 0:
                pos, entry, entry_i = want, px, i
                stop = px - pos * d if d > 0 else 0.0
                g = tp[i - 1]
                goal = px + pos * g if g > 0 else 0.0
                fee_in = px * size * comm
                cash -= fee_in
        dip = np.inf
        lift = -np.inf
        if pos != 0:
            why = -1
            hard = low[i] if pos > 0 else h[i]
            raw = 0.0
            if stop > 0 and ((pos > 0 and low[i] <= stop) or (pos < 0 and h[i] >= stop)):
                why = 1
                raw = min(stop, o[i]) if pos > 0 else max(stop, o[i])
            elif goal > 0 and ((pos > 0 and h[i] >= goal) or (pos < 0 and low[i] <= goal)):
                why = 2
                raw = goal
            if why == 1:
                hard = raw
            dip = cash + (hard - entry) * pos * size
            if dip <= 0 and why != 1:  # the account is empty before the close: closed there
                why = 4
                raw = (entry * pos - cash / size) / (pos - comm) / (1 - pos * fill)
                raw = min(raw, o[i]) if pos > 0 else max(raw, o[i])
                dip = cash + (raw - entry) * pos * size
            if why != 1 and why != 4:
                lift = cash + ((raw if why == 2 else h[i] if pos > 0 else low[i]) - entry) * pos * size
            if why < 0 and i == n - 1:
                why = 3
                raw = c[i]
            if why >= 0:
                px = raw * (1 - pos * fill)
                fee = px * size * comm
                pnl = (px - entry) * pos * size - fee
                cash += pnl
                if why == 4:
                    why, cash = 1, min(cash, 0.0)
                _record(trades, k, entry_i, i, pos, entry, px, size, pnl - fee_in, why)
                k += 1
                blocked = pos  # wait for a new signal before entering the same way again
                pos = 0
        position[i] = pos * size if pos != 0 else 0.0
        equity[i] = cash + (c[i] - entry) * pos * size if pos != 0 else cash
        worst[i] = min(equity[i], dip)
        best[i] = max(equity[i], lift)
        if equity[i] <= 0:  # ruined: the position was closed above, nothing more can be traded
            position[i] = 0.0
            equity[i:] = worst[i:] = best[i:] = min(equity[i], 0.0)
            break
    return equity, worst, best, position, trades[:k]


@njit(cache=True)
def _ride(o, h, low, c, target, sl, tp, more, cash, risk, alloc, max_lev, short_ok, fill, comm, nights):
    """The same account as `_run`, with the columns of rules.distances: a stop that follows, partial exits, a limit of bars, of trades and of hours.
    A trade sold in several times is written once, at its average price."""
    n = len(c)
    equity = np.empty(n)
    worst = np.empty(n)
    best = np.empty(n)
    position = np.zeros(n)
    trades = np.empty((n + 1, 8))
    k = pos = entry_i = blocked = today = done = 0
    size = entry = stop = goal = fee_in = peak = whole = banked = sold = 0.0
    moved = False
    rest = -1  # first bar where a new trade is allowed
    day = np.nan
    rule = (0.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0)  # trail, start, breakeven, partials (distances then shares), bars, wait
    equity[0] = worst[0] = best[0] = cash
    for i in range(1, n):
        if more[i, 10] != day:
            day, today = more[i, 10], 0
        if pos != 0:
            due = c[i - 1] * size * nights[0 if pos > 0 else 1, i]
            cash -= due
            fee_in += due
        want = target[i - 1]
        fresh = abs(want) == 2
        want = np.sign(want)
        if want < 0 and not short_ok:
            want = 0
        if want != blocked or fresh:
            blocked = 0
        late = pos != 0 and rule[5] > 0 and i - entry_i >= rule[5]
        if pos != 0 and (want != pos or late):
            px = o[i] * (1 - pos * fill)
            fee = px * size * comm
            pnl = (px - entry) * pos * size - fee
            cash += pnl
            _record(trades, k, entry_i, i, pos, entry, (sold + px * size) / whole, whole, banked + pnl - fee_in, 4 if want == pos else 0)
            k += 1
            if want == pos and not fresh:
                blocked = pos
            rest = i + int(rule[6])
            pos = 0
        if pos == 0 and want != 0 and blocked == 0 and cash > 0 and i >= rest and not (more[i - 1, 11] > 0 and today >= more[i - 1, 11]):
            px = o[i] * (1 + want * fill)
            d = sl[i - 1]
            if np.isnan(d):
                size = 0.0
            elif d > 0:
                size = cash * risk / d
            else:
                size = cash * alloc / px
            size = min(size, cash * max_lev / px)
            if size > 0:
                pos, entry, entry_i = want, px, i
                stop = px - pos * d if d > 0 else 0.0
                g = tp[i - 1]
                goal = px + pos * g if g > 0 else 0.0
                fee_in = px * size * comm
                cash -= fee_in
                m = more[i - 1]  # read once, at the decision
                rule = (m[0], m[1], m[2], (m[3], m[5], m[7]), (m[4], m[6], m[8]), m[9], m[12])
                whole, banked, sold, done, moved, peak = size, 0.0, 0.0, 0, False, px
                today += 1
        dip = np.inf
        lift = -np.inf
        if pos != 0:
            why = -1
            hard = low[i] if pos > 0 else h[i]
            good = h[i] if pos > 0 else low[i]
            raw = 0.0
            if stop > 0 and ((pos > 0 and low[i] <= stop) or (pos < 0 and h[i] >= stop)):
                why = 1
                raw = min(stop, o[i]) if pos > 0 else max(stop, o[i])
                hard = raw
            dip = cash + (hard - entry) * pos * size
            if dip <= 0 and why != 1:
                why = 6
                raw = (entry * pos - cash / size) / (pos - comm) / (1 - pos * fill)
                raw = min(raw, o[i]) if pos > 0 else max(raw, o[i])
                dip = cash + (raw - entry) * pos * size
            if why < 0:
                while done < 3 and rule[3][done] > 0 and (good - (entry + pos * rule[3][done])) * pos >= 0 and not (goal > 0 and rule[3][done] >= abs(goal - entry)):
                    part = rule[4][done] * whole
                    level = entry + pos * rule[3][done]
                    px = level * (1 - pos * fill)
                    got = (px - entry) * pos * part - px * part * comm
                    cash += got
                    banked += got
                    sold += px * part
                    size -= part
                    done += 1
                if goal > 0 and (good - goal) * pos >= 0:
                    why = 2
                    raw = goal
                lift = cash + ((raw if why == 2 else good) - entry) * pos * size
            if why < 0 and more[i, 13] > 0:
                why = 4
                raw = c[i]
            if why < 0 and i == n - 1:
                why = 3
                raw = c[i]
            if why >= 0:
                px = raw * (1 - pos * fill)
                fee = px * size * comm
                pnl = (px - entry) * pos * size - fee
                cash += pnl
                if why == 6:
                    why, cash = 1, min(cash, 0.0)
                elif why == 1 and moved:
                    why = 5
                _record(trades, k, entry_i, i, pos, entry, (sold + px * size) / whole, whole, banked + pnl - fee_in, why)
                k += 1
                blocked = pos
                rest = i + 1 + int(rule[6])
                pos = 0
            else:  # for the next bar
                peak = max(peak, good) if pos > 0 else min(peak, good)
                run = (peak - entry) * pos
                if rule[2] > 0 and run >= rule[2] and (stop == 0 or (entry - stop) * pos > 0):
                    stop, moved = entry, True
                if rule[0] > 0 and run >= rule[1]:
                    line = peak - pos * rule[0]
                    if line > 0 and (stop == 0 or (line - stop) * pos > 0):
                        stop, moved = line, True
                line = more[i, 14 if pos > 0 else 15]  # a level read again at this close
                if line > 0 and (stop == 0 or (line - stop) * pos > 0):
                    stop, moved = line, True
        position[i] = pos * size if pos != 0 else 0.0
        equity[i] = cash + (c[i] - entry) * pos * size if pos != 0 else cash
        worst[i] = min(equity[i], dip)
        best[i] = max(equity[i], lift)
        if equity[i] <= 0:
            position[i] = 0.0
            equity[i:] = worst[i:] = best[i:] = min(equity[i], 0.0)
            break
    return equity, worst, best, position, trades[:k]


@dataclass
class Result:
    timestamps: pd.Series
    equity: np.ndarray
    worst: np.ndarray
    position: np.ndarray
    trades: np.ndarray
    metrics: dict[str, float]
    best: np.ndarray | None = None

    def trades_table(self, last: int | None = None) -> list[dict]:
        ts = self.timestamps
        return [{"entry_time": ts.iloc[int(t[0])].isoformat(), "exit_time": ts.iloc[int(t[1])].isoformat(),
                 "side": int(t[2]), "entry": t[3], "exit": t[4], "size": t[5], "pnl": t[6], "reason": REASONS[int(t[7])]}
                for t in (self.trades[-last:] if last else self.trades)]


def paid(trades: np.ndarray, costs: Costs) -> dict[str, np.ndarray]:
    """What each trade paid, by kind of cost, in money. Nights can be negative: the trade received more than it paid."""
    moved = (trades[:, 3] + trades[:, 4]) * trades[:, 5]
    fee = moved * costs.commission_bps / 1e4
    held = (trades[:, 4] - trades[:, 3]) * trades[:, 2] * trades[:, 5] - fee - trades[:, 6]  # what is missing from the result
    return {"spread": moved * costs.spread_bps / 2e4, "slippage": moved * costs.slippage_bps / 1e4, "commission": fee,
            "financing": held if costs.nights() else np.zeros(len(trades))}


def backtest(df: pd.DataFrame, target: np.ndarray, sl: np.ndarray | None = None, tp: np.ndarray | None = None, more: np.ndarray | None = None,
             costs: Costs = Costs(), account: Account = Account()) -> Result:
    n = len(df)
    if n < 3:
        raise ValueError("at least 3 bars are needed")
    if len(target) != n:
        raise ValueError("signal and data have different lengths")
    if min(costs.spread_bps, costs.slippage_bps, costs.commission_bps, costs.financing) < 0:
        raise ValueError("costs cannot be negative")
    zeros = np.zeros(n)
    o, h, low, c = (df[k].to_numpy("float64") for k in ("open", "high", "low", "close"))
    series = (o, h, low, c, np.asarray(target, "int64"), zeros if sl is None else np.asarray(sl, "float64"), zeros if tp is None else np.asarray(tp, "float64"))
    play, series = (_ride, (*series, np.ascontiguousarray(more, "float64"))) if more is not None and more.shape[1] else (_run, series)
    equity, worst, best, position, trades = play(
        *series, float(account.cash), float(account.risk),
        float(account.allocation), float(account.max_leverage), account.allow_short, costs.fill(), costs.commission_bps / 1e4,
        overnight.shares(df["timestamp"], costs.financing, costs.carry))
    from .metrics import compute
    return Result(df["timestamp"], equity, worst, position, trades, compute(df["timestamp"], equity, position, trades), best)
