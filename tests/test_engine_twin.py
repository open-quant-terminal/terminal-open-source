"""The engine against a second one, written from the documented rules with another structure, on many random strategies.

The twin keeps an order book and a journal of cash movements. It shares no code with openterminal/engine.py.
"""
import numpy as np
import pandas as pd
import pytest

from openterminal import rules
from openterminal.connectors import demo
from openterminal.engine import Account, Costs, backtest
from openterminal.indicators import Cache
from openterminal.nights import table
from openterminal.strategy import generate, library, run, signals
from tests.conftest import make_bars

EXACT = Costs(0, 0, 0)


class Twin:
    def __init__(self, bars, target, sl, tp, costs, account, more=None):
        self.rows = list(bars[["open", "high", "low", "close"]].itertuples(index=False, name=None))
        self.days = [t.date() for t in bars["timestamp"]]
        self.when = list(bars["timestamp"])
        self.target, self.sl, self.tp, self.costs, self.account = target, sl, tp, costs, account
        self.cash, self.held, self.log, self.equity, self.worst, self.muted = account.cash, None, [], [], [], None
        self.more, self.free, self.count = more if more is not None and more.shape[1] else None, 0, {}

    def nights(self, i):
        """Percent per year times nights, counted one by one: each 17:00 of New York between the two bars, three on Wednesday."""
        c = self.costs
        if not c.carry:
            return (self.days[i] - self.days[i - 1]).days * c.financing
        _, base, quote = c.carry.split(":")
        total, day = 0.0, (self.when[i - 1].tz_convert("America/New_York") - pd.Timedelta(days=1)).normalize()
        while (end := day.tz_localize(None).replace(hour=17).tz_localize("America/New_York")) <= self.when[i]:
            if end > self.when[i - 1] and day.weekday() < 5:
                rate = {k: [v for d, v in table()["rates"][k] if d <= day.date().isoformat()][-1] for k in (base, quote)}
                total += (3 if day.weekday() == 2 else 1) * (c.financing + self.held["way"] * (rate[quote] - rate[base]))
            day = (day.tz_localize(None) + pd.Timedelta(days=1)).tz_localize("America/New_York")
        return total

    def price(self, raw, way):
        """What is really paid: half the spread and the slippage always go against us."""
        c = self.costs
        return raw + way * raw * (c.spread_bps * 0.5 + c.slippage_bps) * 0.0001

    def fee(self, px, size):
        return px * size * self.costs.commission_bps * 0.0001

    def leave(self, i, raw, why):
        h, self.held = self.held, None
        px = self.price(raw, -h["way"])
        out = self.fee(px, h["size"])
        gain = h["way"] * h["size"] * (px - h["px"])
        self.cash += gain - out
        sales = [*h["sales"], (px, h["size"], gain - out)]
        whole = sum(s[1] for s in sales)
        self.log.append((h["i"], i, h["way"], h["px"], sum(s[0] * s[1] for s in sales) / whole, whole, sum(s[2] for s in sales) - h["fee"], why))
        self.free = i + h["wait"] + (why not in ("signal", "late"))

    def value(self, raw):
        return self.cash + (self.held["way"] * self.held["size"] * (raw - self.held["px"]) if self.held else 0)

    def play(self):
        self.equity.append(self.cash)
        self.worst.append(self.cash)
        for i in range(1, len(self.rows)):
            if self.held:  # every night between the two bars, on the value at the last close
                night = self.nights(i) * 0.01 / 365 * self.rows[i - 1][3] * self.held["size"]
                self.cash -= night
                self.held["fee"] += night
            opening, high, low, close = self.rows[i]
            wish, new = int(self.target[i - 1]), False
            if wish in (2, -2):
                wish, new = wish // 2, True
            if wish == -1 and not self.account.allow_short:
                wish = 0
            if self.muted is not None and (new or wish != self.muted):
                self.muted = None
            if self.held and self.held["way"] != wish:
                self.leave(i, opening, "signal")
            elif self.held and self.held["bars"] and i == self.held["i"] + self.held["bars"]:
                self.leave(i, opening, "late")
                self.log[-1] = (*self.log[-1][:-1], "time")
                self.muted = None if new else wish
            full = self.more is not None and self.more[i - 1, 11] and self.count.get(self.more[i, 10], 0) >= self.more[i - 1, 11]
            if not self.held and wish and self.muted is None and self.cash > 0 and i >= self.free and not full:
                self.enter(i, opening, wish)
            dip = np.inf
            if self.held:
                dip = self.inside(i, opening, high, low, close)
            self.equity.append(self.value(close))
            self.worst.append(min(dip, self.equity[-1]))
            if self.equity[-1] <= 0:
                rest = len(self.rows) - i - 1
                self.equity[-1] = self.worst[-1] = min(self.equity[-1], 0)
                self.equity += [self.equity[-1]] * rest
                self.worst += [self.worst[-1]] * rest
                break
        return self

    def enter(self, i, opening, way):
        room = self.sl[i - 1]
        if np.isnan(room):
            return
        px = self.price(opening, way)
        size = self.cash * self.account.risk / room if room > 0 else self.cash * self.account.allocation / px
        size = min(size, self.cash * self.account.max_leverage / px)
        gain = self.tp[i - 1]
        self.held = {"i": i, "way": way, "px": px, "size": size, "fee": self.fee(px, size),
                     "stop": px - way * room if room > 0 else None, "goal": px + way * gain if gain > 0 else None,
                     "sales": [], "wait": 0, "bars": 0, "asked": [], "seen": [px], "first": None}
        if self.more is not None:
            m = self.more[i - 1]
            self.held.update(wait=int(m[12]), bars=int(m[9]), asked=[(m[k], m[k + 1] * size) for k in (3, 5, 7) if m[k] > 0], first=self.held["stop"])
            self.held["move"] = (m[0], m[1], m[2])
            self.count[self.more[i, 10]] = self.count.get(self.more[i, 10], 0) + 1
        self.cash -= self.held["fee"]

    def wiped(self, opening):
        """The price where closing leaves nothing, found by halving. A bar that opens past it is closed at its open."""
        h, left = self.held, lambda raw: self.value(self.price(raw, -h["way"])) - self.fee(self.price(raw, -h["way"]), h["size"])
        if left(opening) <= 0:
            return opening
        good, bad = opening, 0 if h["way"] == 1 else opening * 1000
        for _ in range(200):
            mid = (good + bad) / 2
            good, bad = (mid, bad) if left(mid) > 0 else (good, mid)
        return bad

    def inside(self, i, opening, high, low, close):
        h = self.held
        bad, good = (low, high) if h["way"] == 1 else (high, low)
        stopped = h["stop"] is not None and h["stop"] > 0 and (bad - h["stop"]) * h["way"] <= 0
        if stopped:
            gapped = (opening - h["stop"]) * h["way"] < 0
            level = opening if gapped else h["stop"]
            dip = self.value(level)
            self.leave(i, level, "stop" if self.more is None or h["stop"] == h["first"] else "trail")
        else:
            dip = self.value(bad)
            if dip <= 0:
                dip = self.value(self.wiped(opening))
                self.leave(i, self.wiped(opening), "stop")
                self.cash = min(self.cash, 0)
            else:
                while h["asked"] and (good - h["px"]) * h["way"] >= h["asked"][0][0] and not (h["goal"] and h["asked"][0][0] >= abs(h["goal"] - h["px"])):
                    far, part = h["asked"].pop(0)
                    px = self.price(h["px"] + h["way"] * far, -h["way"])
                    net = h["way"] * part * (px - h["px"]) - self.fee(px, part)
                    self.cash += net
                    h["size"] -= part
                    h["sales"].append((px, part, net))
            if not self.held:
                pass
            elif h["goal"] is not None and (good - h["goal"]) * h["way"] >= 0 and h["goal"] > 0:
                self.leave(i, h["goal"], "target")
            elif self.more is not None and self.more[i, 13]:
                self.leave(i, close, "time")
            elif i == len(self.rows) - 1:
                self.leave(i, close, "end")
        if not self.held:
            self.muted = h["way"]
        elif "move" in h:
            h["seen"].append(good)
            top = max(h["seen"]) if h["way"] == 1 else min(h["seen"])
            gap, start, even = h["move"]
            lines = [h["stop"]] * (h["stop"] is not None) + [h["px"]] * bool(even and abs(top - h["px"]) >= even)
            lines += [top - h["way"] * gap] * bool(gap and abs(top - h["px"]) >= start) + [self.more[i, 14 if h["way"] == 1 else 15]]
            lines = [x for x in lines if x > 0]
            if lines:
                h["stop"] = max(lines) if h["way"] == 1 else min(lines)
        return dip


def same(bars, target, sl, tp, more, costs, account):
    a, b = backtest(bars, target, sl, tp, more, costs, account), Twin(bars, target, sl, tp, costs, account, more).play()
    np.testing.assert_allclose(a.equity, b.equity, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(a.worst, b.worst, rtol=1e-9, atol=1e-6)
    assert len(a.trades) == len(b.log)
    for x, y in zip(a.trades_table(), b.log, strict=True):
        assert (x["side"], x["reason"]) == (y[2], y[7])
        np.testing.assert_allclose([x["entry"], x["exit"], x["size"], x["pnl"]], y[3:7], rtol=1e-8, atol=1e-6)
    return len(a.trades)


@pytest.mark.parametrize("part", range(4))
def test_two_engines_agree(part):
    bars = demo(f"TWIN{part}", "1h", 1500)
    # opening gaps, so that stops are jumped over
    rng = np.random.default_rng(part)
    shift = np.exp(np.cumsum(np.where(rng.random(len(bars)) < 0.05, rng.normal(0, 0.02, len(bars)), 0)))
    bars[["open", "high", "low", "close"]] = bars[["open", "high", "low", "close"]].mul(shift, axis=0)
    cache, total = Cache(bars), 0
    accounts = [Account(), Account(risk=0.05, max_leverage=20), Account(allow_short=False), Account(allocation=8, max_leverage=30)]
    for k, spec in enumerate([*generate(60, part), *library()[part::40]]):
        total += same(bars, *signals(spec, cache), Costs(k % 5, k % 3, k % 4, k % 3 * 6.0, ("", "fx:EUR:USD", "fx:AUD:JPY")[k // 2 % 3]), accounts[k % 4])
    assert total > 1500


@pytest.mark.parametrize("part", range(3))
def test_two_engines_agree_on_every_exit(part):
    """A stop that follows, breakeven, partial exits, a limit of bars, of trades, a wait and hours, drawn together at random."""
    bars, rng = demo(f"EXIT{part}", "15m", 3000), np.random.default_rng(part)
    cache, total, seen = Cache(bars), 0, set()
    for k, spec in enumerate(generate(90, 100 + part)):
        size = lambda low, high: {"kind": str(rng.choice(["atr", "percent", "r"])), "v": round(float(rng.uniform(low, high)), 2)}  # noqa: E731
        e = {}
        if rng.random() < .6:
            e["trail"] = {**size(.3, 2), "start": float(rng.choice([0, .5, 1]))}
        if rng.random() < .4:
            e["breakeven"] = size(.2, 1.5)
        if rng.random() < .5:
            e["partials"] = [{**size(.2, 2), "share": .3} for _ in range(int(rng.integers(1, 4)))]
        if rng.random() < .4:
            e["bars"] = int(rng.integers(1, 30))
        if rng.random() < .25:
            n = int(rng.integers(3, 25))
            e["stop"] = {"kind": "level", "long": {"calc": "lowest", "x": ["low"], "n": n}, "short": {"calc": "highest", "x": ["high"], "n": n}, "follow": bool(rng.random() < .8)}
            spec = {**spec, "sl_atr": 0}
        spec = {**spec, "exits": e, "limits": {"day": int(rng.integers(1, 4)), "wait": int(rng.integers(1, 9))} if rng.random() < .5 else {}}
        if rng.random() < .4:
            spec["hours"] = {"from": "09:30", "to": "16:00", "zone": "America/New_York", "flat": bool(rng.random() < .7)}
        account = [Account(), Account(risk=.05, max_leverage=20), Account(allow_short=False)][k % 3]
        s = signals(spec, cache)
        total += same(bars, *s, Costs(k % 5, k % 3, k % 4, k % 3 * 6.0), account)
        seen |= {t["reason"] for t in backtest(bars, *s, account=account).trades_table()}
    assert total > 2000 and {"signal", "stop", "target", "time", "trail"} <= seen


def test_without_any_exit_the_second_path_gives_the_first():
    bars = demo("PATH", "1h", 2000)
    cache = Cache(bars)
    for k, spec in enumerate([*generate(40, 9), *library()[::60]]):
        t, sl, tp, more = signals(spec, cache)
        a, b = (backtest(bars, t, sl, tp, m, Costs(k % 4, 1, k % 3, 5), Account(risk=.02 * (1 + k % 3))) for m in (more, np.zeros((len(bars), rules.WIDTH))))
        for x in ("equity", "worst", "best", "position", "trades"):
            np.testing.assert_allclose(getattr(a, x), getattr(b, x), rtol=1e-12, atol=1e-9)


def test_ruin_inside_a_bar():
    bars = make_bars([[100, 101, 99, 100], [100, 101, 99, 100], [100, 105, 60, 104], [104, 110, 100, 108], [108, 109, 100, 101]])
    r = backtest(bars, np.ones(5, int), costs=EXACT, account=Account(allocation=4, max_leverage=5))
    assert r.trades_table()[0]["reason"] == "stop" and r.trades[0][4] == 75  # four times the money: nothing is left a quarter lower
    assert r.equity[2] <= 0 and (r.equity[2:] == r.equity[2]).all()
    same(bars, np.ones(5, int), np.zeros(5), np.zeros(5), None, EXACT, Account(allocation=4, max_leverage=5))


def test_worst_point_counts_the_wick():
    bars = make_bars([[100, 100, 100, 100], [100, 101, 90, 100], [100, 101, 99, 100], [100, 100, 100, 100]])
    r = backtest(bars, np.ones(4, int), costs=EXACT)
    assert r.equity[1] == 10_000 and r.worst[1] == pytest.approx(9_000)


def test_by_hand():
    """Bought at the open after the signal, 1% risked, stop 2 away, target 4 away, 10 bps of commission each way."""
    bars = make_bars([[100, 101, 99, 100], [100, 102, 99, 101], [101, 105, 100, 104], [104, 104, 104, 104]])
    r = backtest(bars, np.array([1, 1, 1, 1]), np.full(4, 2.0), np.full(4, 4.0), None, Costs(0, 0, 10), Account())
    size = 10_000 * 0.01 / 2
    assert r.trades_table()[0]["exit"] == 104 and r.trades[0][5] == size
    assert r.trades[0][6] == pytest.approx(size * 4 - size * 100 * 0.001 - size * 104 * 0.001)
    assert r.equity[-1] == pytest.approx(10_000 + r.trades[0][6])


def test_figures_match_a_plain_recalculation(bars, cache):
    for spec in library()[::120]:
        r = run(spec, cache)
        eq, m = pd.Series(r.equity, index=r.timestamps), r.metrics
        assert m["total_return"] == pytest.approx(eq.iloc[-1] / eq.iloc[0] - 1)
        assert abs(m["max_drawdown"]) == pytest.approx(-(eq / eq.cummax() - 1).min())
        pnl = r.trades[:, 6]
        assert m["trades"] == len(pnl) and m["win_rate"] == pytest.approx((pnl > 0).mean())
        assert m["profit_factor"] == pytest.approx(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum())
        assert pnl.sum() == pytest.approx(eq.iloc[-1] - eq.iloc[0], rel=1e-6)
