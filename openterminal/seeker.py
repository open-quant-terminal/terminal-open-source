"""Search by goal: the user says what for, the machine makes strategies, sorts them, and judges the last ones once on prices never used.

The prices are cut in two, first: the learned part (70%) serves every choice, the sealed part (30%) is read at the end, for `finalists` strategies at
most. Whatever the number of attempts on the learned part, chance alone then passes the sealed test in at most 5% of the searches, all finalists together.

Definitions
- goal score, on the learned part. challenge: share of replayed accounts that reach every target. funded: share of replayed funded accounts that reach
  a first withdrawal. capital: yearly growth (log) over the largest fall (2% at least).
- luck Sharpe: best yearly Sharpe that as many worthless and unrelated attempts show on average, before costs (optimize.luck_sharpe, with the spread
  of a strategy without edge, 1 / sqrt(years)). It is an average: noise beats it about one time in three.
- overfit: probability of backtest overfitting by CSCV, inside the learned part (optimize.overfitting): the best of one half ranks in the worse half
  afterwards. loses_after: same halves, how often it loses money afterwards. The second one is the one to read, see `after`.
- deflated: probability that the Sharpe of the best one is real after all the attempts, on the learned part.
- p of the sealed test: 1 - probability that the true Sharpe of the sealed part is above zero (skew and tails counted), times the number of strategies
  already judged on these sealed prices, by this search and the earlier ones (Holm). The earlier ones are remembered in seals.json.
A strategy is solid when it passes the sealed test, then is « Good » by the tribunal, where the « tries » trial reads the sealed part.

Measured on 300 markets of pure noise (15,000 hourly bars, 1480 attempts each, 100 per goal, usual costs)
- a « solid » strategy came out of 3 searches (1%, 95% interval 0.2% to 2.9%): 2 for capital, 0 for a challenge, 1 for a funded account.
- the sealed test alone was passed in 7 (2.3%). The best Sharpe beat the luck Sharpe in 90 (30%): that alone proves nothing.
- overfit was 0.27 on average although nothing was there to find, loses_after 0.40.
The power by size of edge was not measured. A strong planted trend is found (tests), a modest one will mostly be missed.
"""
from __future__ import annotations

import itertools
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numba import njit

from . import data, prop, tribunal
from .engine import Account, Costs, Result
from .indicators import Cache
from .metrics import bar_returns, bars_per_year, deflated_sharpe
from .optimize import BLOCKS, Spent, apply, luck_sharpe, maximize, overfitting, tunables
from .robust import slice_of
from .strategy import generate, library, run, spec_id
from .tribunal import say, thin

GOALS = {"challenge": "Passer un challenge", "funded": "Retirer d'un compte financé", "capital": "Faire grandir son capital"}
STAGES = {"generate": "Fabriquer", "screen": "Trier", "refine": "Affiner", "distinct": "Écarter les doublons", "sealed": "Ouvrir la période jamais vue",
          "tribunal": "Passer au tribunal", "sheet": "Rendre la fiche"}
FAMILIES = {"trend": "Tendance", "reversal": "Retour", "breakout": "Cassure", "library": "Classique"}
SHARE, FEWEST, SAME, LEVEL = 0.7, 30, 0.7, 0.05
MOST_BARS, MOST_TRIES, REFINED, TRIALS = 100_000, 20_000, 12, 40
DRAWN = 1200          # points of each kind sent to the screen
STORE = 250_000_000   # bytes of indicators kept at once
SCALES = np.array([0.25, 0.5, 0.75, 1.0])   # never above the loss per trade the user accepts


@dataclass
class Market:
    name: str
    whole: Cache
    past: Cache
    k: int
    ann: float
    starts: np.ndarray     # first bar of each day of the learned part
    calendar: float
    edges: np.ndarray


@dataclass
class Found:
    id: str
    name: str
    family: str
    spec: dict
    market: Market
    score: float
    scale: float
    sharpe: float
    drawdown: float
    trades: int


def market(name: str, df: pd.DataFrame, goal: str) -> Market:
    df = df.tail(MOST_BARS).reset_index(drop=True)
    k, day = len(df) - int(len(df) * (1 - SHARE)), df["timestamp"].dt.floor("D")
    if len(df) < 1000:
        raise ValueError(f"{name} n'a que {len(df)} bougies. Il en faut au moins 1000 : charge un historique plus long.")
    left, need = day.iloc[k:].nunique(), 40 if goal != "capital" else 30
    if left < need:
        raise ValueError(f"{name} ne laisse que {left} jours pour le test final. Il en faut au moins {need} : charge un historique plus long ou une plus grande unité de temps.")
    past = df.iloc[:k].reset_index(drop=True)
    d = day.iloc[:k].to_numpy()
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    span = (df["timestamp"].iloc[k - 1] - df["timestamp"].iloc[0]).total_seconds() / 86400
    return Market(name, Cache(df), Cache(past), k, float(np.sqrt(bars_per_year(past["timestamp"]))), starts, max(1.0, span / max(1, len(starts) - 1)), np.linspace(0, k - 1, BLOCKS + 1).astype(int))


@njit(cache=True)
def _days(eq, worst, best, used, starts):
    m, n = len(starts), len(eq)
    out = np.zeros((5, m))
    base = eq[0]
    for d in range(m):
        a, b = starts[d], starts[d + 1] if d + 1 < m else n
        peak = eq[a - 1] if a else eq[0]
        low, high, drop, any_ = base, base, 0.0, 0.0
        for i in range(a, b):
            if i > a:
                peak = max(peak, best[i - 1], eq[i - 1])
            low, high, drop = min(low, worst[i]), max(high, best[i]), max(drop, peak - worst[i])
            if used[i]:
                any_ = 1.0
        if base > 0:
            out[0, d], out[1, d], out[2, d], out[3, d], out[4, d] = eq[b - 1] / base - 1, low / base - 1, high / base - 1, drop / base, any_
        base = eq[b - 1]
    return out


def days(r: Result, starts: np.ndarray) -> prop.Days:
    """prop.daily, thirty times faster: the days of a market are cut once."""
    used = r.position != 0
    if len(r.trades):
        used[r.trades[:, 0].astype(int)] = used[r.trades[:, 1].astype(int)] = True
    return prop.Days(*_days(r.equity, r.worst, r.best, used, starts))


def rules_for(goal: str, account: str | None) -> prop.Rules | None:
    if goal not in GOALS:
        raise ValueError("Choisis un objectif : challenge, compte financé ou capital personnel.")
    if goal == "capital":
        return None
    a = next((x for x in prop.catalogue()["accounts"] if x["id"] == account), None)
    if a is None:
        raise ValueError("Choisis un compte de prop firm dans la liste.")
    rules = prop.rules_of(a)
    if rules is None:
        raise ValueError("Cette firme ne publie pas assez de règles pour ce compte. Choisis-en un autre.")
    if goal == "challenge":
        if not rules.targets:
            raise ValueError("Ce compte n'a pas de challenge à passer. Choisis l'objectif compte financé.")
        return rules
    return replace(rules, targets=(), drawdown=rules.drawdown_funded or rules.drawdown, drawdown_funded="", lock=rules.lock if rules.lock_funded is None else rules.lock_funded, lock_funded=None)


def growth(equity: np.ndarray, years: float) -> float:
    if equity[-1] <= 0 or equity[0] <= 0 or years <= 0:
        return -1.0
    fall = -float((equity / np.maximum.accumulate(equity) - 1).min())
    return float(np.log(equity[-1] / equity[0]) / years / max(fall, 0.02))


def holm(p: list[float], before: int = 0) -> list[float]:
    """Holm's correction, with `before` tests already spent on the same prices."""
    out, high, m = [1.0] * len(p), 0.0, len(p) + before
    for rank, i in enumerate(np.argsort(p)):
        high = max(high, min(1.0, p[i] * (m - rank)))
        out[i] = high
    return out


def after(blocks: list[np.ndarray]) -> float | None:
    """How often the best trial of one half of the blocks loses money on the other half. The ranking of `overfitting` stays good on a market without
    any edge, since the costs sort the strategies by themselves. This figure does not have that blind spot."""
    if len(blocks) < 10:
        return None
    total, squares = np.stack(blocks).transpose(1, 0, 2)
    halves = list(itertools.combinations(range(BLOCKS), BLOCKS // 2))
    bad = 0
    for h in halves:
        a = list(h)
        pick = int(np.argmax(total[:, a].sum(axis=1) / np.sqrt(np.maximum(squares[:, a].sum(axis=1), 1e-18))))
        bad += total[pick].sum() - total[pick, a].sum() <= 0
    return bad / len(halves)


def opened(name: str, start: str, end: str, add: int) -> int:
    """How many strategies were already judged on prices that overlap these. Then counts `add` more."""
    f = data.home() / "seals.json"
    book = json.loads(f.read_text()) if f.exists() else {}
    rows = book.setdefault(name, [])
    before = sum(x["count"] for x in rows if x["start"] <= end and x["end"] >= start)
    same = next((x for x in rows if x["start"] == start and x["end"] == end), None)
    if same:
        same["count"] += add
    else:
        rows.append({"start": start, "end": end, "count": add})
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(book))
    tmp.replace(f)
    return before


class Search:
    def __init__(self, goal: str, markets: dict[str, pd.DataFrame], account: str | None, seconds: float, loss: float, costs: Costs | dict[str, Costs],
                 money: Account, seed: int, most: int, finalists: int,
                 usable: Callable[[dict], bool], remember: bool, tell: Callable):
        self.rules = rules_for(goal, account)
        if not markets:
            raise ValueError("Choisis au moins un marché déjà chargé.")
        self.goal, self.account, self.seed, self.most, self.finalists, self.usable, self.remember, self.tell = goal, account, seed, most, finalists, usable, remember, tell
        self.markets = [market(n, d, goal) for n, d in markets.items()]
        self.costs = costs if isinstance(costs, dict) else dict.fromkeys(markets, costs)  # each market pays its own
        self.money = replace(money, risk=loss)
        self.begin, self.seconds = time.monotonic(), seconds
        self.attempts, self.kept = 0, []
        self.sharpes: list[float] = []
        self.blocks: list[np.ndarray] = []
        self.funnel = [{"id": k, "name": v, "in": 0, "out": 0, "state": "waiting"} for k, v in STAGES.items()]
        self.status: dict[str, str] = {}
        self.best: Found | None = None

    # ------------------------------------------------ what the screen follows

    def spent(self) -> float:
        return time.monotonic() - self.begin

    def show(self, stage: str, share: float, state: str = "running", log: dict | None = None, point: dict | None = None, **counts):
        i = list(STAGES).index(stage)
        self.funnel[i] = {**self.funnel[i], **counts, "state": state}
        low, high = ((0, 1), (1, 55), (55, 80), (80, 82), (82, 85), (85, 99), (99, 100))[i]
        best = self.best and {"id": self.best.id, "name": self.best.name, "score": self.best.score, "sharpe": self.best.sharpe, "drawdown": self.best.drawdown, "dataset": self.best.market.name}
        self.tell(round(low + (high - low) * min(1.0, share)), stage=stage, log=("line", {**log, "stage": stage}) if log else None, point=point,
                  live={"funnel": list(self.funnel), "attempts": self.attempts, "luck_sharpe": self.luck(), "status": dict(self.status),
                        "best": best, "elapsed": round(self.spent(), 1), "budget": self.seconds})

    def luck(self) -> float | None:
        """The Sharpe of a worthless strategy spreads by 1 / sqrt(years). The shortest history is the one that lies most."""
        if self.attempts < 2:
            return None
        return luck_sharpe(np.array([-1.0, 1.0]) * max(m.ann / np.sqrt(2 * m.k) for m in self.markets), self.attempts)

    # ------------------------------------------------ one attempt, on the learned part only

    def measure(self, spec: dict, m: Market, count: bool = True) -> tuple[Found | None, bool]:
        """The strategy with its score, and whether it passes the first sorting: enough trades, a gain on each half of the learned part."""
        if len(m.past._store) * m.k * 12 > STORE / len(self.markets):
            m.past._store.clear()
        self.attempts += count
        try:
            r = run(spec, m.past, self.costs[m.name], self.money)
        except ValueError:
            return None, False
        n, eq = len(r.trades), r.equity
        x = bar_returns(eq)
        sd = x.std(ddof=1)
        if n < FEWEST or sd < 1e-12:
            return None, False
        sharpe = float(x.mean() / sd * m.ann)
        if count:
            self.sharpes.append(sharpe)
            if len(self.blocks) < 5000:
                self.blocks.append(np.array([np.add.reduceat(v, m.edges[:-1]) for v in (x[:m.edges[-1]], x[:m.edges[-1]] ** 2)]))
        scale = 1.0
        if self.rules is None:
            score = growth(eq, len(eq) / m.ann**2)
        else:
            rate = prop.rates(days(r, m.starts), self.rules, SCALES, 400 if eq[-1] > eq[0] else 100, calendar=m.calendar)  # a losing one is only drawn
            z = int(np.argmax(rate))
            score, scale = float(rate[z]), float(SCALES[z])
        half = eq[len(eq) // 2]
        return Found(spec_id(spec), "", "", spec, m, score, scale, sharpe, r.metrics["max_drawdown"], n), bool(eq[0] < half < eq[-1])

    def candidates(self):
        """Textbook strategies first, then new ones, one family after the other. All have a stop: without one, no loss per trade can be promised."""
        book = [s for s in library() if s.get("sl_atr") and self.usable(s)]
        random.Random(self.seed).shuffle(book)
        for s in book[:300]:
            yield "library", s["name"], s
        for b in range(10**9):
            kind = ("trend", "reversal", "breakout")[b % 3]
            for s in generate(100, self.seed * 100_003 + b + 1, kind):
                if self.usable(s):
                    yield kind, s["name"].partition(" · ")[2], s

    def screen(self) -> list[Found]:
        until, seen, good, i, kept = self.seconds * 0.55, set(), [], 0, 0
        self.show("generate", 0, log=say("Bougies pour apprendre : {b:i}. La fin de l'historique est mise sous scellés.", b=sum(m.k for m in self.markets)))
        self.show("generate", 1, "running")
        for kind, name, s in self.candidates():
            if self.attempts >= self.most or (self.attempts >= 20 and self.spent() > until):
                break
            if s["id"] in seen:
                continue
            seen.add(s["id"])
            i += 1
            f, ok = self.measure(s, self.markets[i % len(self.markets)])
            if f is None:
                if i % 50 == 0:
                    self.show("screen", max(self.spent() / until, i / self.most), **{"in": i, "out": kept})
                continue
            f.family, f.name = FAMILIES[kind], f"{FAMILIES[kind]} {i:04d} · {name}" if kind != "library" else name
            log = None
            if ok and f.score > 0:
                good.append(f)
                if self.best is None or f.score > self.best.score:
                    self.best = f
                    log = say("Meilleure pour l'instant : {n}, score {s:2}, Sharpe {h:2}.", n=f.name, s=f.score, h=f.sharpe)
            self.funnel[0] = {**self.funnel[0], "in": i, "out": i}
            kept += ok and f.score > 0
            shown = kept <= DRAWN if ok and f.score > 0 else i - kept <= DRAWN
            if shown or log or i % 20 == 0:
                self.show("screen", max(self.spent() / until, i / self.most), log=log, point=self.point(f, "kept" if ok and f.score > 0 else "out") if shown or log else None,
                          **{"in": i, "out": kept})
            if len(good) > 600:
                good = sorted(good, key=lambda x: -x.score)[:300]
        self.funnel[0] = {**self.funnel[0], "in": i, "out": i, "state": "done"}
        self.show("screen", 1, "done", log=say("{n:i} stratégies essayées, {k:i} gagnent sur les deux moitiés de la période d'apprentissage.", n=i, k=kept), **{"in": i, "out": kept})
        return sorted(good, key=lambda x: -x.score)

    def point(self, f: Found, status: str) -> dict:
        return {"id": f.id, "x": round(-f.drawdown, 4), "y": round(f.score, 4), "family": f.family, "status": status,
                "name": f.name, "sharpe": round(f.sharpe, 2), "trades": f.trades, "dataset": f.market.name}

    # ------------------------------------------------ fewer and better

    def moves(self, f: Found) -> pd.Series:
        eq = run(f.spec, f.market.past, self.costs[f.market.name], self.money).equity
        s = f.market.starts
        last = eq[np.r_[s[1:] - 1, len(eq) - 1]]
        return pd.Series(last / np.r_[eq[0], last[:-1]] - 1, index=f.market.past.df["timestamp"].iloc[s].dt.floor("D"))

    def distinct(self, rows: list[Found], most: int, look: int = 80) -> list[Found]:
        """Best first. A strategy whose days move like those of a better one (correlation of SAME or more) is the same bet."""
        out: list[tuple[Found, pd.Series]] = []
        for f in rows[:look]:
            x = self.moves(f)
            both = [pd.concat([x, y], axis=1, join="inner").corr().iloc[0, 1] for _, y in out]
            if all(not c >= SAME for c in both):
                out.append((f, x))
            if len(out) == most:
                break
        return [f for f, _ in out]

    def refine(self, rows: list[Found]) -> list[Found]:
        base, begin, until = self.distinct(rows, REFINED), self.spent(), self.seconds * 0.8
        out, better = [], 0
        for i, f in enumerate(base):
            params, top = tunables(f.spec), [f]
            stop = begin + (until - begin) * (i + 1) / len(base)

            def score(u, i=i, f=f, params=params, top=top, stop=stop):
                if self.spent() > stop and score.n:
                    raise Spent
                score.n += 1
                new, ok = self.measure(apply(f.spec, params, [p.value(v) for p, v in zip(params, u, strict=True)]), f.market)
                if new is None:
                    return -9.0
                new.family, new.name = f.family, f.name + " · affinée"
                if ok and new.score > top[0].score:
                    top[0] = new
                    if self.best is None or new.score > self.best.score:
                        self.best = new
                self.show("refine", (i + score.n / TRIALS) / len(base), point=self.point(new, "refined"), **{"in": len(base), "out": len(out)})
                return new.score if ok else new.score - 5
            score.n = 0
            if params:
                maximize("bayes_tpe", score, len(params), TRIALS, self.seed + i)
            better += top[0] is not f
            out.append(top[0])
        self.show("refine", 1, "done", log=say("Stratégies affinées : {n:i}. De meilleurs réglages trouvés pour {b:i}.", n=len(base), b=better), **{"in": len(base), "out": len(out)})
        return sorted(out, key=lambda x: -x.score)

    # ------------------------------------------------ the sealed part

    def aim(self, r: Result, m: Market, sealed: bool) -> dict:
        """The goal, on one side of the seal, with the size already set in the engine."""
        if self.rules is None:
            eq = r.equity[m.k - 1:] if sealed else r.equity[:m.k]
            return {"score": growth(eq, len(eq) / m.ann**2)}
        d, calendar = prop.daily(r)
        cut = int((pd.DatetimeIndex(r.timestamps).floor("D").unique() < r.timestamps.iloc[m.k].floor("D")).sum())
        part = prop.Days(*(x[cut:] if sealed else x[:cut] for x in d))
        o = prop.play(part, self.rules, [1.0], prop.PATHS, 0, calendar)[0]
        won = prop.goal(o, self.rules)[0]
        p, when = float(won.mean()), o[0, :, 1 if self.rules.targets else 3]
        return {"score": p, "error": float(1.96 * np.sqrt(p * (1 - p) / prop.PATHS)), "median_days": float(np.median(when[won])) if won.any() else None, "days": len(part.ret)}

    def judge(self, rows: list[Found]) -> list[dict]:
        chance = prop.luck(self.rules) if self.rules and self.rules.targets else None
        self.show("sealed", 0, log=say("On ouvre les scellés, une seule fois. Finalistes à juger : {n:i}.", n=len(rows)), **{"in": len(rows), "out": 0})
        sheets, before = [], 0
        for m in {id(f.market): f.market for f in rows}.values():
            ts, mine = m.whole.df["timestamp"], sum(f.market is m for f in rows)
            if self.remember:  # counted before looking: a search stopped here has still opened the seal
                before += opened(m.name, ts.iloc[m.k].isoformat(), ts.iloc[-1].isoformat(), mine)
        for f in rows:
            m, money = f.market, replace(self.money, risk=self.money.risk * f.scale)
            r = run(f.spec, m.whole, self.costs[m.name], money)
            x = bar_returns(r.equity)[m.k - 1:]
            sheets.append({"id": f.id, "name": f.name, "family": f.family, "dataset": m.name, "spec": {**f.spec, "name": f.name, "id": f.id}, "risk": money.risk, "found": f, "money": money,
                           "learned": slice_of(r, 0, m.k), "sealed": slice_of(r, m.k, len(r.equity)), "goal": {"learned": self.aim(r, m, False), "sealed": self.aim(r, m, True), "luck": chance},
                           "p": 1 - deflated_sharpe(x, np.zeros(2), 1), "curve": [*thin(r.equity[:m.k] / money.cash, 112), *thin(r.equity[m.k:] / money.cash, 48)], "split": 112, "tribunal": None})
        judged = len(rows) + before
        for s, p in zip(sheets, holm([s["p"] for s in sheets], before), strict=True):
            t, goal = s["sealed"], s["goal"]["sealed"]["score"]
            s["p_corrected"], s["judged"] = p, judged
            if t["return"] <= 0:
                s["status"], s["reason"] = "rejected", say("Elle perd sur la période jamais vue : {r:%}.", r=t["return"])
            elif t["trades"] < 10:
                s["status"], s["reason"] = "unproven", say("Seulement {n:i} trades sur la période jamais vue : trop peu pour conclure.", n=t["trades"])
            elif p > LEVEL:
                s["status"], s["reason"] = "unproven", say("Elle gagne sur la période jamais vue, mais le hasard fait aussi bien dans {p:%} des cas.", p=p)
            elif chance is not None and goal <= chance:
                s["status"], s["reason"] = "unproven", say("Elle gagne, mais ne passe le challenge que dans {g:%} des cas. Le pur hasard fait {c:%}.", g=goal, c=chance)
            else:
                s["status"], s["reason"] = "survivor", say("Elle passe le test sur la période jamais vue : {r:%}.", r=t["return"])
            self.status[s["id"]] = s["status"]
            self.show("sealed", 1, log={**s["reason"], "name": s["name"]}, **{"in": len(rows), "out": sum(x.get("status") == "survivor" for x in sheets)})
        self.show("sealed", 1, "done")
        alive = [s for s in sheets if s["status"] == "survivor"]
        for i, s in enumerate(alive):
            def tell(done, stage=None, log=None, live=None, i=i, s=s):
                self.show("tribunal", (i + done / 100) / len(alive), **{"in": len(alive)})
                if live:
                    self.tell(round(85 + 14 * (i + done / 100) / len(alive)), live={"tribunal": {"id": s["id"], "name": s["name"], **live}} if "trials" in live else None)
            m = s["found"].market
            s["tribunal"] = tribunal.judge(s["spec"], m.whole, self.costs[m.name], s["money"], 1 - SHARE, True, self.attempts, seed=self.seed, sealed={"judged": judged}, tell=tell)
            v = s["tribunal"]["verdict"]
            s["status"] = "solid" if v["id"] == "good" else "unproven" if v["id"] == "doubt" else "rejected"
            if s["status"] != "solid":
                s["reason"] = say("Elle passe la période jamais vue, mais pas le tribunal. Verdict : {v}.", v=v["name"])
            else:
                s["reason"] = say("Elle passe la période jamais vue et le tribunal.")
            self.status[s["id"]] = s["status"]
        solid = sum(s["status"] == "solid" for s in sheets)
        self.show("tribunal", 1, "done", log=say("Good au tribunal : {n:i} sur {m:i}.", n=solid, m=len(alive)) if alive else say("Aucune finaliste n'arrive jusqu'au tribunal."),
                  **{"in": len(alive), "out": solid})
        for s in sheets:
            s.pop("found"), s.pop("money")
        return sheets

    # ------------------------------------------------ the whole search

    def risk(self) -> dict:
        """What the number of attempts is worth, on the learned part."""
        b, luck = self.best, self.luck()
        deflated = None
        if b:
            x = bar_returns(run(b.spec, b.market.past, self.costs[b.market.name], self.money).equity)
            deflated = deflated_sharpe(x, np.array([-1.0, 1.0]) / np.sqrt(2 * len(x)), self.attempts)
        top = max(self.sharpes) if self.sharpes else None
        over, loses = overfitting(self.blocks), after(self.blocks)
        text = (say("Trop peu d'essais exploitables pour mesurer le surapprentissage.") if loses is None else
                say("Risque élevé : la meilleure d'une moitié du passé perd sur l'autre moitié dans {p:%} des cas.", p=loses) if loses >= 0.3 else
                say("Risque modéré : la meilleure d'une moitié du passé perd sur l'autre moitié dans {p:%} des cas.", p=loses) if loses >= 0.1 else
                say("Risque faible : la meilleure d'une moitié du passé perd sur l'autre moitié dans {p:%} des cas. Cela ne dit rien de l'avenir.", p=loses))
        return {"attempts": self.attempts, "measured": len(self.sharpes), "best_sharpe": top, "luck_sharpe": luck, "beats_luck": top is not None and luck is not None and top > luck,
                "overfit": over, "loses_after": loses, "deflated": deflated, "text": text}

    def go(self) -> dict:
        rows = self.screen()
        sheets, last = [], []
        if rows:
            better = self.refine(rows)
            last = self.distinct(better, self.finalists)
            for f in last:
                self.status[f.id] = "finalist"
            self.show("distinct", 1, "done", log=say("Finalistes vraiment différentes : {n:i}. Les autres faisaient le même pari ou étaient moins bonnes.", n=len(last)),
                      **{"in": len(better), "out": len(last)})
            sheets = self.judge(last)
        else:
            for s in ("refine", "distinct", "sealed", "tribunal"):
                self.show(s, 1, "skipped")
        solid = [s for s in sheets if s["status"] == "solid"]
        sheets.sort(key=lambda s: ("solid", "unproven", "rejected").index(s["status"]))
        title = say("Aucune stratégie validée") if not solid else say("Une stratégie validée") if len(solid) == 1 else say("{n:i} stratégies validées", n=len(solid))
        text = (say("Trouvé en {a:i} essais, confirmé sur la période jamais vue et devant le tribunal. Teste en simulation avant tout argent réel.", a=self.attempts) if solid else
                say("{a:i} essais, et aucune stratégie n'apporte de preuve suffisante. C'est le résultat le plus fréquent, et il t'évite de risquer ton argent sur du hasard.", a=self.attempts))
        tips = [] if solid else [say("Charge un historique plus long : une petite différence a besoin de beaucoup de trades pour se voir."), say("Essaie un autre marché ou une autre unité de temps."),
                                 say("Ne relance pas dix fois sur les mêmes prix : chaque essai rend le test final plus sévère.")]
        out = {"goal": self.goal, "goal_name": GOALS[self.goal], "account": self.account, "outcome": "found" if solid else "nothing", "title": title, "text": text, "tips": tips, "sheets": sheets,
               "risk": self.risk(), "funnel": self.funnel, "seconds": round(self.spent(), 1), "seed": self.seed, "status": self.status, "judged": sheets[0]["judged"] if sheets else 0,
               "markets": [{"dataset": m.name, "learned": m.k, "sealed": len(m.whole.df) - m.k, "start": m.whole.df["timestamp"].iloc[0].isoformat(),
                            "seal": m.whole.df["timestamp"].iloc[m.k].isoformat(), "end": m.whole.df["timestamp"].iloc[-1].isoformat()} for m in self.markets]}
        self.show("sheet", 1, "done", log=title, **{"in": len(sheets), "out": len(solid)})
        return {**out, "funnel": self.funnel}


def search(goal: str, markets: dict[str, pd.DataFrame], account: str | None = None, minutes: float = 2, loss: float = 0.01, costs: Costs | dict[str, Costs] = Costs(),
           money: Account = Account(), seed: int = 0,
           most: int = MOST_TRIES, finalists: int = 3, usable: Callable[[dict], bool] = lambda s: True, remember: bool = True, tell: Callable = lambda *a, **k: None) -> dict:
    """`loss`: largest share of the capital one trade may lose at its stop. `most`: attempts of the first sorting. Same seed and same count of attempts, same answer."""
    if not 0 < loss <= 0.1:
        raise ValueError("La perte maximum par trade doit être entre 0 et 10 % du capital.")
    if not 1 <= finalists <= 5 or not 20 <= most <= MOST_TRIES:
        raise ValueError(f"Choisis de 1 à 5 finalistes et de 20 à {MOST_TRIES} essais.")
    return Search(goal, markets, account, minutes * 60, loss, costs, money, seed, most, finalists, usable, remember, tell).go()
