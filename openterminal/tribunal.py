"""The tribunal: one strategy, twelve trials in a row, a verdict whose rules are written down.

Every trial runs on the learned part of the prices (the first `1 - unseen`). The sealed part is read by one trial only, once,
and only when `reveal` is true: same rule as the Backtest tab. A sealed period left closed forbids « Good ».

Definitions
- p of the luck trial: (1 + random runs at least as good) / (runs + 1). A random run keeps the number, the length and the side of the
  positions, the stops, the sizes and the costs, and moves the entries to random dates (same draw as robust.random_entries).
- deflated Sharpe: probability that the true Sharpe is above zero after `tries` attempts (Bailey and Lopez de Prado, 2014).
- noisy prices: decisions are read on prices moved by a normal noise of NOISE x ATR, orders are filled at the true prices. Filling them at
  the noisy price would hand a false profit to every strategy that buys weakness.
- without the best climate, or the best trades: each trade counts as a share of the equity it was taken with, and the trades left are multiplied
  together. A sum of money divided by the first capital would go below -100% on an account that has grown.
- neighbours: every setting moved together by up to 30%, at random.

Verdict
- Échec: one key trial fails (luck, costs, unseen, tries), or three of the others.
- Good: the four key trials pass, no other one fails, two doubts at most, and the sealed period was opened.
- Doute: everything else.
The thresholds (30 and 100 trades, 5%, 80%, 70%, half the profit, 4 parts out of 6, 2% of the trades) are customary or arbitrary. What was
measured is what they give together: see scripts/calibrate_tribunal.py and the figures below.

Measured on 15,000 hourly bars, usual costs, sealed part opened, seeds never used to choose the thresholds
- noise (clustered, fat-tailed or rising random walks), 1200 random strategies: 0.3% Good, 3.4% doubt. With costs ten to twenty times lower, 900
  strategies: 1.7% Good. The aim was 5% at most.
- best of 100 on noise, 200 markets: 0% Good when the 100 attempts are declared, 21% when the user says 1. The count of attempts matters most.
- planted trend, 60 markets per size, Good at a mean yearly Sharpe after costs of 0.8 / 1.8 / 2.9 / 4.9: 8% / 40% / 80% / 100%.
- planted return to the mean, at 0.5 / 1.4 / 2.2 / 3.8: 2% / 3% / 28% / 87%. Many trades and small gains: doubled costs stop it.
So a true but modest edge often gets « Échec » on this length of history: it means « not proven ».
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .engine import Account, Costs, Result, backtest
from .indicators import Cache
from .metrics import bar_returns, bars_per_year, deflated_sharpe
from .optimize import apply, setting_value, tunables
from .robust import by_regime, shares, slice_of
from .strategy import run, signals, validate

NOISE = 0.1
PATHS = {"quick": (500, 40, 60), "full": (2000, 150, 200)}   # random dates, noisy prices, neighbours
TIMES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
KEY = ("luck", "costs", "unseen", "tries")
FEWEST = 300
TITLES = {
    "trades": ("Assez de trades", "Y a-t-il assez de trades pour juger ?"),
    "luck": ("Face au hasard", "Fait-elle mieux que des entrées tirées au hasard ?"),
    "costs": ("Frais doublés", "Gagne-t-elle encore si les frais doublent ?"),
    "delay": ("Une bougie de retard", "Tient-elle si chaque ordre part une bougie plus tard ?"),
    "noise": ("Prix bruités", "Tient-elle si les prix bougent un tout petit peu ?"),
    "neighbours": ("Réglages voisins", "Tient-elle si on change un peu ses réglages ?"),
    "periods": ("Période par période", "Gagne-t-elle à plusieurs moments de l'histoire ?"),
    "regimes": ("Tous les climats", "Gagne-t-elle encore sans son climat de marché préféré ?"),
    "few": ("Sans ses meilleurs trades", "Gagne-t-elle encore sans ses 2 % de meilleurs trades ?"),
    "hold": ("Face au marché", "Fait-elle mieux que garder le marché sans rien faire ?"),
    "tries": ("Nombre d'essais", "Le résultat survit-il au nombre de versions essayées ?"),
    "unseen": ("Période jamais vue", "Gagne-t-elle sur la période gardée de côté ?"),
}
RULES = (
    "Good : les quatre épreuves clés passent, aucune autre n'échoue, deux doutes au plus.",
    "Doute : tous les autres cas. Sans ouvrir la période jamais vue, pas de Good possible.",
    "Échec : une épreuve clé échoue, ou trois des autres.",
    "Épreuves clés : face au hasard, frais doublés, période jamais vue, nombre d'essais.",
)
CAUTION = "Good ne promet aucun gain : les pièges habituels sont écartés, rien de plus. Échec dit que la preuve manque, pas que l'idée est mauvaise."
Tell = Callable[..., None]


def say(template: str, **values) -> dict:
    """A sentence, and what is needed to say it in another language. Formats: {x:%} share, {x:i} whole number, {x:2} two decimals."""
    text = template
    for k, v in values.items():
        x = "aucun" if v is None else str(v)
        if v is not None and not isinstance(v, str):
            text = text.replace(f"{{{k}:%}}", f"{v * 100:.1f} %".replace(".", ","))
            text = text.replace(f"{{{k}:i}}", f"{v:,.0f}".replace(",", "\u202f")).replace(f"{{{k}:2}}", f"{v:.2f}".replace(".", ","))
        for f in ("", ":%", ":i", ":2"):
            text = text.replace(f"{{{k}{f}}}", x)
    return {"text": text, "template": template, "values": values}


def thin(v: np.ndarray, n: int = 120) -> list[float]:
    return np.asarray(v)[np.unique(np.linspace(0, len(v) - 1, min(n, len(v))).astype(int))].round(5).tolist()


def random_dates(spec: dict, cache: Cache, costs: Costs, account: Account, paths: int, seed: int = 0):
    """Yields the total return of the same positions placed at random dates. Same draws as robust.random_entries, one value at a time."""
    target, sl, tp = signals(spec, cache)
    done = backtest(cache.df, target, sl, tp, costs, account)
    way, first = np.sign(target), done.trades[:, 0].astype(int) - 1
    change = np.r_[np.flatnonzero(way[1:] != way[:-1]) + 1, len(way)]
    hold = np.minimum(change[np.searchsorted(change, first, side="right")], np.r_[first[1:], len(way)]) - first
    side, idle, rng = done.trades[:, 2].astype(int), int(len(way) - hold.sum()), np.random.default_rng(seed)
    for _ in range(paths):
        order = rng.permutation(len(hold))
        n = np.empty(2 * len(hold) + 1, int)
        v = np.zeros_like(n)
        n[::2], n[1::2], v[1::2] = np.diff(np.r_[0, np.sort(rng.integers(0, idle + 1, len(hold))), idle]), hold[order], side[order]
        want = np.repeat(v, n)
        want[(np.cumsum(n) - n)[1::2]] *= 2
        yield backtest(cache.df, want, sl, tp, costs, account).metrics["total_return"]


def noisy(cache: Cache, rng: np.random.Generator, size: float = NOISE) -> Cache:
    """Every price moved a little, bars still possible. The open of a bar moves with the close before it."""
    df = cache.df
    atr = np.nan_to_num(cache.get("ATR", {"timeperiod": 14})[0])
    e, u, d = (rng.normal(0, size, len(df)) * atr for _ in range(3))
    tiny = 1e-9
    c = np.maximum(df["close"].to_numpy("float64") + e, tiny)
    o = np.maximum(df["open"].to_numpy("float64") + np.r_[0, e[:-1]], tiny)
    h = np.maximum(df["high"].to_numpy("float64") + u, np.maximum(o, c))
    low = np.maximum(np.minimum(df["low"].to_numpy("float64") + d, np.minimum(o, c)), tiny)
    return Cache(df.assign(open=o, high=h, low=low, close=c))


def neighbour(spec: dict, rng: np.random.Generator, reach: float = 0.3) -> dict:
    params = tunables(spec)
    values = []
    for p, f in zip(params, rng.uniform(1 - reach, 1 + reach, len(params)), strict=True):
        base = setting_value(spec, p.paths[0])
        v = base * f
        if p.integer:
            v = max(1, round(v))
            if v == base:  # a small whole number still has to move
                v = max(1, base + (1 if f > 1 else -1))
            v = int(v)
        values.append(v)
    return apply(spec, params, values)


def _state(good: bool, fair: bool) -> str:
    return "pass" if good else "doubt" if fair else "fail"


class Court:
    """What the trials share. Each trial returns (value, threshold, unit, state, reason, drawing)."""

    def __init__(self, spec: dict, cache: Cache, costs: Costs, account: Account, unseen: float, reveal: bool, tries: int, mode: str, seed: int, sealed: dict | None, tell: Tell):
        self.spec, self.whole, self.costs, self.account, self.seed, self.tries, self.sealed, self.tell = spec, cache, costs, account, seed, tries, sealed, tell
        self.unseen, self.reveal = unseen, reveal
        self.paths = PATHS[mode]
        self.k = len(cache.df) - int(len(cache.df) * unseen)
        self.cache = Cache(cache.df.iloc[:self.k].reset_index(drop=True)) if unseen else cache
        self.r: Result = run(spec, self.cache, costs, account)
        self.net, self.n = self.r.metrics["total_return"], len(self.r.trades)
        self.live = lambda share, **x: None

    def follow(self, values, total: int, real: float | None = None, threshold: float | None = None) -> np.ndarray:
        """Collects a distribution and shows it while it grows."""
        got, step = [], max(1, total // 25)
        for i, v in enumerate(values):
            got.append(v)
            if i % step == step - 1 or i == total - 1:
                self.live((i + 1) / total, samples=np.round(got[-1500:], 5).tolist(), real=real, threshold=threshold)
        return np.array(got)

    def trades(self):
        n = self.n
        why = ("{n:i} trades : assez pour que les chiffres veuillent dire quelque chose." if n >= 100 else "{n:i} trades : un peu juste, les chiffres restent flous." if n >= 30
               else "{n:i} trades : trop peu pour conclure quoi que ce soit.")
        return n, 100, "count", _state(n >= 100, n >= 30), say(why, n=n), {"kind": "gauge", "value": n, "marks": [30, 100]}

    def luck(self):
        x = self.follow(random_dates(self.spec, self.cache, self.costs, self.account, self.paths[0], self.seed), self.paths[0], self.net)
        p = float((1 + (x >= self.net).sum()) / (len(x) + 1))
        why = "Sur {n:i} versions aux dates tirées au hasard, {p:%} font aussi bien." + (
            " Le hasard explique mal ce résultat." if p < 0.05 else " Le hasard peut donner ce résultat.")
        return p, 0.05, "share", _state(p < 0.05, p < 0.2), say(why, n=len(x), p=p), {
            "kind": "dots", "samples": x[:1500].round(5).tolist(), "real": self.net, "mark": float(np.percentile(x, 95)), "unit": "share"}

    def costs_(self):
        free = self.costs.fill() + self.costs.commission_bps == 0
        base, s = Costs() if free else self.costs, signals(self.spec, self.cache)
        y = []
        for t in TIMES:
            c = replace(base, spread_bps=base.spread_bps * t, slippage_bps=base.slippage_bps * t, commission_bps=base.commission_bps * t)
            y.append(backtest(self.cache.df, *s, c, self.account).metrics["total_return"])
            self.live(len(y) / len(TIMES), x=list(TIMES[:len(y)]), y=list(y))
        double = y[TIMES.index(2.0)]
        one = y[TIMES.index(1.0)]
        why = ("Avec des frais doublés, le résultat est de {r:%}." if double > 0 else "Elle gagne aux frais prévus, mais des frais doublés la font passer à {r:%}." if one > 0
               else "Elle perd déjà avec les frais prévus. Doublés, ils la mènent à {r:%}.")
        if free:
            why += " Tu n'avais mis aucun frais, on a pris des frais ordinaires."
        return double, 0.0, "share", _state(double > 0, one > 0), say(why, r=double), {"kind": "line", "x": list(TIMES), "y": y, "mark_x": 2.0, "mark_y": 0.0, "unit": "share"}

    def delay(self):
        late = [np.r_[np.zeros(1, x.dtype), x[:-1]] for x in signals(self.spec, self.cache)]
        r = backtest(self.cache.df, *late, self.costs, self.account)
        v = r.metrics["total_return"]
        kept = v / self.net if self.net > 0 else None
        why = ("Elle perd déjà sans retard." if self.net <= 0 else "Avec une bougie de retard, elle garde {k:%} de son gain." if v > 0 else "Une seule bougie de retard suffit à effacer le gain.")
        return kept, 0.5, "share", _state(kept is not None and kept >= 0.5, kept is not None and v > 0), say(why, k=kept), {
            "kind": "curves", "names": ["À l'heure", "Une bougie plus tard"], "curves": [thin(self.r.equity / self.account.cash), thin(r.equity / self.account.cash)]}

    def noise(self):
        rng, curves = np.random.default_rng(self.seed + 1), []

        def go():
            for _ in range(self.paths[1]):
                r = backtest(self.cache.df, *signals(self.spec, noisy(self.cache, rng)), self.costs, self.account)
                if len(curves) < 40:
                    curves.append(thin(r.equity / self.account.cash, 80))
                yield r.metrics["total_return"]
        x = self.follow(go(), self.paths[1], self.net, 0.0)
        good = float((x > 0).mean())
        return good, 0.8, "share", _state(good >= 0.8, good >= 0.5), say("Elle gagne dans {g:%} des {n:i} versions aux prix légèrement bruités.", g=good, n=len(x)), {
            "kind": "fan", "samples": x.round(5).tolist(), "curves": curves, "real": self.net, "line": thin(self.r.equity / self.account.cash, 80)}

    def neighbours(self):
        if not tunables(self.spec):
            return None, 0.7, "share", "none", say("Cette stratégie n'a aucun réglage à bouger."), {"kind": "dots", "samples": [], "real": self.net, "mark": 0.0, "unit": "share"}
        rng = np.random.default_rng(self.seed + 2)

        def go():
            for _ in range(self.paths[2]):
                try:
                    yield run(neighbour(self.spec, rng), self.cache, self.costs, self.account).metrics["total_return"]
                except ValueError:  # some combinations make no sense
                    continue
        x = self.follow(go(), self.paths[2], self.net, 0.0)
        good = float((x > 0).mean()) if len(x) else 0.0
        return good, 0.7, "share", _state(good >= 0.7, good >= 0.5), say("{g:%} des {n:i} réglages voisins gagnent aussi.", g=good, n=len(x)), {
            "kind": "dots", "samples": x.round(5).tolist(), "real": self.net, "mark": 0.0, "unit": "share"}

    def periods(self):
        edges = np.linspace(0, self.k, 7).astype(int)
        parts = [slice_of(self.r, a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        good = sum(p["return"] > 0 for p in parts)
        return good, 4, "count", _state(good >= 4, good == 3), say("Elle gagne sur {g:i} des 6 périodes.", g=good), {
            "kind": "bars", "labels": [p["start"][:10] for p in parts], "values": [p["return"] for p in parts], "trades": [p["trades"] for p in parts], "unit": "share"}

    def regimes(self):
        rows = by_regime(self.r, self.cache)["rows"]
        net = [x["curve"][-1] - 1 for x in rows]  # the trades of this climate alone, one after the other
        best, total = int(np.argmax(net)), float(np.log1p(shares(self.r)).sum())
        rest = float(np.expm1(total - np.log(max(1 + net[best], 1e-300))))
        why = "Sans les trades de son climat préféré, le résultat reste de {r:%}." if rest > 0 else "Hors de son climat préféré, elle ne gagne pas. Le résultat devient {r:%}."
        return rest, 0.0, "share", _state(rest > 0, total > 0), say(why, r=rest), {
            "kind": "bars", "labels": [x["regime"] for x in rows], "values": net, "trades": [x["trades"] for x in rows], "best": best, "unit": "share"}

    def few(self):
        grow = np.sort(np.log1p(shares(self.r)))[::-1]
        left = np.expm1(grow.sum() - np.r_[0, np.cumsum(grow)])  # result without the best trade, the two best, and so on
        cut = min(self.n, max(1, round(self.n * 0.02)))
        v, most = float(left[cut]), min(self.n, max(5, cut * 3))
        why = "Sans son meilleur trade, le résultat devient {r:%}." if cut == 1 else "Sans ses {c:i} meilleurs trades, le résultat devient {r:%}."
        at = np.unique(np.linspace(0, most, min(60, most + 1)).astype(int))
        return v, 0.0, "share", _state(v > 0, left[1] > 0), say(why, c=cut, r=v), {"kind": "line", "x": at.tolist(), "y": left[at].tolist(), "mark_x": cut, "mark_y": 0.0, "unit": "share"}

    def hold(self):
        close = self.cache.df["close"].to_numpy("float64")
        line = close / close[0]
        x, ann = bar_returns(line), np.sqrt(bars_per_year(self.cache.df["timestamp"]))
        still = float(x.mean() / x.std(ddof=1) * ann) if x.std(ddof=1) > 1e-12 else 0.0
        mine, fall = self.r.metrics["sharpe"], float((line / np.maximum.accumulate(line) - 1).min())
        calmer = self.net > 0 and self.r.metrics["max_drawdown"] > fall
        return mine, still, "ratio", _state(mine > still and self.net > 0, calmer), say(
            "Son Sharpe est de {a:2}, celui du marché gardé sans rien faire est de {b:2}.", a=mine, b=still), {
            "kind": "curves", "names": ["Stratégie", "Marché gardé"], "curves": [thin(self.r.equity / self.account.cash), thin(line)]}

    def attempts(self):
        """`sealed`: the caller chose the strategy on the learned part alone and opened the seal for `judged` finalists. Only those count then."""
        x, tries = bar_returns(self.r.equity), self.tries
        if self.sealed:
            x, tries = bar_returns(run(self.spec, self.whole, self.costs, self.account).equity)[self.k - 1:], self.sealed["judged"]
        spread = np.array([-1.0, 1.0]) / np.sqrt(2 * len(x))  # what luck alone spreads over this many bars

        def f(n: int) -> float:
            return deflated_sharpe(x, spread, n)
        v = f(tries)
        steps = sorted({1, 3, 10, 30, 100, 300, 1000, 10_000, 100_000, tries})
        why = ("Après {t:i} finalistes jugés sur la période jamais vue, il reste {v:%} de chances que l'avantage soit réel." if self.sealed
               else "Pour {t:i} version essayée, il reste {v:%} de chances que l'avantage soit réel." if tries == 1
               else "Pour {t:i} versions essayées, il reste {v:%} de chances que l'avantage soit réel.")
        return v, 0.95, "share", _state(v >= 0.95, v >= 0.8), say(why, t=tries, v=v), {
            "kind": "line", "x": steps, "y": [f(n) for n in steps], "mark_x": tries, "mark_y": 0.95, "unit": "share", "log_x": True}

    def last(self):
        if not self.unseen:
            return None, 0.0, "share", "doubt", say("Tu n'as gardé aucune période de côté. Rien ne prouve qu'elle marche ailleurs."), {"kind": "curve", "curve": [], "split": None}
        if not self.reveal:
            return None, 0.0, "share", "doubt", say("La période de côté est encore fermée. Ouvre-la quand la stratégie est définitive."), {
                "kind": "curve", "curve": thin(self.r.equity / self.account.cash, 160), "split": None}
        r = run(self.spec, self.whole, self.costs, self.account)
        s, share = slice_of(r, self.k, len(r.equity)), self.k / len(r.equity)
        why = ("Sur la période jamais vue : {r:%} avec {n:i} trades." if s["trades"] >= 10 else "Sur la période jamais vue : {r:%}, mais avec {n:i} trades seulement.")
        state = _state(s["return"] > 0 and s["trades"] >= 10, s["trades"] < 10)
        return s["return"], 0.0, "share", state, say(why, r=s["return"], n=s["trades"]), {
            "kind": "curve", "curve": [*thin(r.equity[:self.k] / self.account.cash, 112), *thin(r.equity[self.k:] / self.account.cash, 48)], "split": 112 if self.k >= 112 else self.k,
            "share": share, "sharpe": s["sharpe"], "drawdown": s["drawdown"]}


ORDER = (("trades", Court.trades), ("luck", Court.luck), ("costs", Court.costs_), ("delay", Court.delay), ("noise", Court.noise), ("neighbours", Court.neighbours),
         ("periods", Court.periods), ("regimes", Court.regimes), ("few", Court.few), ("hold", Court.hold), ("tries", Court.attempts), ("unseen", Court.last))
NEEDS = {"luck", "delay", "regimes", "few", "tries"}  # meaningless under 10 trades


def verdict(trials: list[dict]) -> dict:
    """Applies RULES. `weighs`: what decided, the most serious first."""
    by = {t["id"]: t for t in trials}
    others = [t for t in trials if t["id"] not in KEY]
    key_fail, fails = [t for t in trials if t["id"] in KEY and t["state"] == "fail"], [t for t in others if t["state"] == "fail"]
    doubts = [t for t in trials if t["state"] == "doubt"]
    if key_fail or len(fails) >= 3:
        name, weighs = "Échec", key_fail + fails
    elif all(by[k]["state"] == "pass" for k in KEY) and not fails and len(doubts) <= 2:
        name, weighs = "Good", [by[k] for k in KEY] + doubts
    else:
        name, weighs = "Doute", [t for t in doubts if t["id"] in KEY] + fails + [t for t in doubts if t["id"] not in KEY] + [by[k] for k in KEY if by[k]["state"] == "none"]
    return {"id": {"Échec": "fail", "Good": "good", "Doute": "doubt"}[name], "name": name,
            "weighs": [{"id": t["id"], "name": t["name"], "state": t["state"], "reason": t["reason"]} for t in weighs[:6]],
            "count": {s: sum(t["state"] == s for t in trials) for s in ("pass", "doubt", "fail", "none")}, "rules": list(RULES), "caution": CAUTION}


def judge(spec: dict, cache: Cache, costs: Costs = Costs(), account: Account = Account(), unseen: float = 0.3, reveal: bool = False, tries: int = 1,
          mode: str = "quick", seed: int = 0, sealed: dict | None = None, tell: Tell = lambda *a, **k: None) -> dict:
    validate(spec)
    if mode not in PATHS:
        raise ValueError("Choisis le mode rapide ou complet.")
    if len(cache.df) - int(len(cache.df) * unseen) < FEWEST:
        raise ValueError(f"Il faut au moins {FEWEST} bougies hors de la période gardée de côté. Prends un historique plus long.")
    court = Court(spec, cache, costs, account, unseen, reveal, tries, mode, seed, sealed, tell)
    done: list[dict] = []
    for i, (name, f) in enumerate(ORDER):
        title, question = TITLES[name]

        def live(share: float, now=i, about=name, **x):
            tell(round(100 * (now + share) / len(ORDER)), live={"trial": about, "progress": round(share, 3), **x})
        court.live = live
        tell(round(100 * i / len(ORDER)), stage=name, live={"trial": name, "name": title, "question": question, "progress": 0.0,
                                                                                 **dict.fromkeys(("samples", "real", "threshold", "x", "y"))})
        if name in NEEDS and court.n < 10:
            value, threshold, unit, state, reason, draw = None, None, "share", "none", say("Moins de 10 trades : cette épreuve ne peut pas être jugée."), {"kind": "empty"}
        else:
            value, threshold, unit, state, reason, draw = f(court)
        done.append({"id": name, "name": title, "question": question, "key": name in KEY, "value": value, "threshold": threshold, "unit": unit, "state": state, "reason": reason, "draw": draw})
        tell(round(100 * (i + 1) / len(ORDER)), log=("trial_done", {"name": title, "result": state, "text": reason["text"]}), live={"trial": name, "progress": 1.0, "trials": list(done)})
    df, r = cache.df, court.r
    x = shares(r)
    return {"verdict": verdict(done), "trials": done, "metrics": r.metrics, "tries": tries, "mode": mode, "seed": seed, "opened": bool(unseen and reveal),
            "sample": {"bars": court.k, "sealed_bars": len(df) - court.k, "trades": len(r.trades), "average_trade": float(x.mean()) if len(x) else None,
                       "start": df["timestamp"].iloc[0].isoformat(), "end": df["timestamp"].iloc[court.k - 1].isoformat(), "last": df["timestamp"].iloc[-1].isoformat()}}
