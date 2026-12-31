"""Does the live account still behave like its backtest?

Thousands of live accounts are drawn from the trades of the backtest (blocks of neighbours, which keeps streaks). Each draw first redraws the backtest itself:
with 60 trades its average is not well known, and the corridor is wider for it. Three things are followed after each trade:
- the cumulated result, the number of winning trades, and the time taken by the trades.

Bands: 50% and 90% of the draws, at each trade taken alone.
Status: the user looks every day, and a curve that is looked at 200 times leaves a 90% band by luck one time in two. So the limit is another, wider one.
- distance = (live - expected) / spread, where the spread counts the trades to come and what the backtest leaves unknown: sd x sqrt(k + k²/m) after k trades, m in the backtest;
- the limit is the distance that only 2.5% of the drawn accounts pass at any moment of the horizon, on any of the three measures. Each drawn account is judged
  with the average and spread of its own redrawn backtest, as the user is with his. Under 200 backtest trades the 2.5% shrink in proportion: a short sample hides its rare trades.
Under EARLY trades « rien d'anormal » is not said as good news: the status is « Trop tôt pour juger ». A limit already passed is still said.
« Hors du couloir » = passed at least once. « À surveiller » = the same with 20%. The real rate of false alarms is measured in the tests.
"""
from __future__ import annotations

from bisect import bisect_left

import numpy as np
import pandas as pd

HORIZON = 200    # trades the limit is made for. Doubled when the live account has more
OUT, WATCH = 0.025, 0.20
FULL = 200       # backtest trades under which the limit is moved further: a short sample hides its rare trades
FIRST = 5        # trades before anything is judged
EARLY = 20       # trades before a quiet account may be called normal
PATHS = 2000
MIN_BACKTEST = 30
MEASURES = ("result", "wins", "time")
STATUS = {"early": "Trop tôt pour juger", "in": "Dans le couloir", "watch": "À surveiller", "out": "Hors du couloir"}


def _index(rng: np.random.Generator, paths: int, m: int, n: int, size: int) -> np.ndarray:
    first = rng.integers(0, m, (paths, n // size + 1), dtype=np.int32)
    return ((first[:, :, None] + np.arange(size, dtype=np.int32)) % m).reshape(paths, -1)[:, :n]


def draw(x: np.ndarray, gap: np.ndarray, n: int, paths: int = PATHS, seed: int = 0) -> tuple[dict, dict]:
    """Running totals of `paths` accounts of `n` trades, and what each would expect from its own backtest. x: result of each backtest trade, gap: hours since the trade before."""
    rng, m = np.random.default_rng(seed), len(x)
    size = max(1, round(m ** (1 / 3)))
    world = _index(rng, paths, m, m, size)  # another backtest that could have been seen
    pick = np.take_along_axis(world, _index(rng, paths, m, n, size), axis=1)
    time = gap[pick]
    time[:, 0] = 0
    shown = {"result": np.cumsum(x[pick], axis=1), "wins": np.cumsum(x[pick] > 0, axis=1, dtype=float), "time": np.cumsum(time, axis=1)}
    live = _index(rng, paths, m, n, size)   # accounts of the real strategy, judged from the redrawn backtests
    late = gap[live]
    late[:, 0] = 0
    lines = {"result": np.cumsum(x[live], axis=1), "wins": np.cumsum(x[live] > 0, axis=1, dtype=float), "time": np.cumsum(late, axis=1)}
    z = {k: distance(v, expect(x[world], gap[world], n)[k]) for k, v in lines.items()}
    return shown, z


def expect(x: np.ndarray, gap: np.ndarray, n: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Middle and spread of each measure after 1 to n trades, from the backtest alone. The last axis of x and gap holds its trades."""
    m, k = x.shape[-1], np.arange(1, n + 1)
    p = (x > 0).mean(axis=-1, keepdims=True)
    q = (p * m + 2) / (m + 4)  # with 40 trades all won, a loss is still possible
    out = {}
    for name, mean, sd, count in (("result", x.mean(axis=-1, keepdims=True), x.std(axis=-1, keepdims=True), k), ("wins", p, np.sqrt(q * (1 - q)), k),
                                  ("time", gap.mean(axis=-1, keepdims=True), gap.std(axis=-1, keepdims=True), k - 1)):
        out[name] = mean * count, np.maximum(sd * np.sqrt(count + count**2 / m), 1e-9 * np.abs(mean) + 1e-12)
    return out


def distance(line: np.ndarray, e: tuple) -> np.ndarray:
    return (line - e[0][..., :line.shape[-1]]) / e[1][..., :line.shape[-1]]


def calibrate(x: np.ndarray, gap: np.ndarray, n: int, paths: int = PATHS, seed: int = 0) -> dict:
    horizon = HORIZON
    while horizon < n:
        horizon *= 2
    shown, z = draw(x, gap, horizon, paths, seed)
    far = np.max([np.abs(v[:, FIRST - 1:]).max(axis=1) for v in z.values()], axis=0)
    return {"horizon": horizon, "draws": shown, "scale": expect(x, gap, horizon), "out": float(np.quantile(far, 1 - OUT * min(1, len(x) / FULL))), "watch": float(np.quantile(far, 1 - WATCH))}


def status(cal: dict, x: np.ndarray, gap: np.ndarray, waiting: float = 0.0) -> dict:
    """The live trades against the limits. `waiting`: hours since the last entry, which count if they are already too long."""
    n = len(x)
    lines = {"result": np.cumsum(x), "wins": np.cumsum(x > 0).astype(float), "time": np.cumsum(np.r_[0.0, gap[1:]]) if n else np.zeros(0)}
    z = {k: distance(v, cal["scale"][k]) for k, v in lines.items()}
    out = {"n": n, "status": "in", "why": None, "side": None, "since": None, "lines": lines, "z": z}
    for level in ("out", "watch"):
        hits = [(int(at[0]) + FIRST, k) for k, v in z.items() if len(at := np.flatnonzero(np.abs(v[FIRST - 1:]) > cal[level]))]
        if FIRST <= n + 1 <= cal["horizon"] and waiting:  # the next trade is late: its time can only grow
            mid, spread = cal["scale"]["time"]
            if (lines["time"][-1] + waiting - mid[n]) / spread[n] > cal[level]:
                hits.append((n + 1, "time"))
        if hits:
            k, why = min(hits)
            return {**out, "status": level, "why": why, "since": min(k, n), "side": "above" if k > n or z[why][k - 1] > 0 else "below"}
    return out


def needed(cal: dict, x: np.ndarray, seed: int = 1) -> dict:
    """Trades before a strategy that has lost its edge (same trades, average brought to zero) leaves the corridor in 8 cases out of 10."""
    mean, sd, m = float(x.mean()), float(x.std()), len(x)
    if mean <= 0 or sd == 0:
        return {"trades": None, "beyond": False}
    pick = _index(np.random.default_rng(seed), 1000, m, cal["horizon"], max(1, round(m ** (1 / 3))))
    gone = np.maximum.accumulate(distance(np.cumsum(x[pick] - mean, axis=1), cal["scale"]["result"])[:, FIRST - 1:] < -cal["out"], axis=1).mean(axis=0)
    if gone[-1] >= 0.8:
        return {"trades": int(np.argmax(gone >= 0.8)) + FIRST, "beyond": False}
    # Past the horizon: mean x k = (limit + 0.84) x sd x sqrt(k + k²/m). No answer when the backtest itself is too short to know its average.
    left = (mean / (sd * (cal["out"] + 0.84))) ** 2 - 1 / m
    return {"trades": int(np.ceil(1 / left)) if left > 0 and 1 / left < 1e6 else None, "beyond": True}


# ---------------------------------------------------------------- trades of any origin

def table(trades: list[dict], cash: float | None = None, factor: float = 1.0) -> pd.DataFrame:
    """entry, exit, side, price and x: the result as a share of the capital. `cash`: fixed capital the money is divided by, None = `x` is already there."""
    t = pd.DataFrame({"entry": pd.to_datetime([t.get("entry_time") or t["exit_time"] for t in trades], utc=True, format="ISO8601"),
                      "exit": pd.to_datetime([t["exit_time"] for t in trades], utc=True, format="ISO8601"), "side": [int(t["side"]) for t in trades], "price": [float(t["entry"]) for t in trades],
                      "out": [float(t["exit"]) for t in trades], "x": [float(t["x"] if cash is None else t["net"] / cash) * factor for t in trades]})
    if not np.isfinite(t[["price", "out", "x"]].to_numpy()).all():
        raise ValueError("Un trade contient un nombre illisible.")
    return t.sort_values("entry", kind="stable").reset_index(drop=True)


def twins(live: pd.DataFrame, theory: pd.DataFrame, step: float) -> tuple[list[tuple[int, int]], set[int]]:
    """Each live trade with the one the backtest takes at the same time and the same way, within one bar. Also the backtest trades left alone."""
    start = theory["entry"].dt.as_unit("ns").astype("int64").to_numpy() / 1e9
    free, pairs = set(range(len(theory))), []
    for i, (a, side) in enumerate(zip(live["entry"].dt.as_unit("ns").astype("int64") / 1e9, live["side"], strict=True)):
        k = bisect_left(start, a - step)
        near = [j for j in range(k, min(k + 20, len(start))) if j in free and abs(start[j] - a) <= step and theory["side"].iloc[j] == side]
        if near:
            j = min(near, key=lambda j: abs(start[j] - a))
            free.discard(j)
            pairs.append((i, j))
    return pairs, free


def slippage(live: pd.DataFrame, theory: pd.DataFrame, step: float, expected: float) -> dict | None:
    """Each live trade next to the one the backtest takes at the same time and the same way, within one bar. In basis points of the price, positive = worse than the backtest.
    `expected`: what the backtest already pays on each fill."""
    if not len(live) or not len(theory):
        return None
    pairs, free = twins(live, theory, step)
    from_, to = live["entry"].iloc[0] - pd.Timedelta(seconds=step), live["entry"].iloc[-1] + pd.Timedelta(seconds=step)
    missed = sum(from_ <= theory["entry"].iloc[j] <= to for j in free)
    out = {"matched": len(pairs), "extra": len(live) - len(pairs), "missed": int(missed), "mean": None, "low": None, "high": None, "exit_mean": None, "assumed": expected, "worse": None}
    if len(pairs) >= 5:
        i, j = (np.array(v) for v in zip(*pairs, strict=True))
        side = live["side"].to_numpy()[i]
        cost = side * (live["price"].to_numpy()[i] / theory["price"].to_numpy()[j] - 1) * 1e4
        leave = -side * (live["out"].to_numpy()[i] / theory["out"].to_numpy()[j] - 1) * 1e4
        e = 2.8 * cost.std(ddof=1) / np.sqrt(len(cost))  # looked at every day: wider than the 1.96 of a single look
        out.update(mean=float(cost.mean()), low=float(cost.mean() - e), high=float(cost.mean() + e), exit_mean=float(np.median(leave)), worse=bool(cost.mean() - e > 0))
    return out


def study(past: pd.DataFrame, live: pd.DataFrame, now: pd.Timestamp | None = None, theory: pd.DataFrame | None = None, step: float = 3600,
          expected: float = 0.0, paths: int = PATHS, seed: int = 0) -> dict:
    """`past`: backtest trades closed before the first live one, never the same days. `theory`: what the backtest does on the live days."""
    if len(past) < MIN_BACKTEST:
        raise ValueError(f"Il faut au moins {MIN_BACKTEST} trades de backtest avant le début du direct. Il y en a {len(past)}.")
    past = past.tail(5000)
    x, gap = past["x"].to_numpy(), np.r_[0.0, np.diff(past["entry"].dt.as_unit("ns").astype("int64")) / 3.6e12]
    gap[0] = np.median(gap[1:])
    y = live["x"].to_numpy()
    wait = np.r_[0.0, np.diff(live["entry"].dt.as_unit("ns").astype("int64")) / 3.6e12] if len(live) else np.zeros(0)
    cal = calibrate(x, gap, len(y) + 1, paths, seed)
    silent = max(0.0, (now - live["entry"].iloc[-1]).total_seconds() / 3600) if now is not None and len(live) else 0.0
    s = status(cal, y, wait, silent)
    need, n = needed(cal, x), len(y)
    if s["status"] == "in" and n < EARLY:
        s["status"] = "early"
    top = min(cal["horizon"], max(50, int(n * 1.5)))
    bands = np.percentile(cal["draws"]["result"][:, :top], [5, 25, 50, 75, 95], axis=0)
    mid, spread = (v[:top] for v in cal["scale"]["result"])

    def pair(a, b, k):
        """The live figure, the one of the backtest, and where 90% of accounts with this many trades stand."""
        v = cal["draws"][k][:, n - 1] if n else None
        return {"live": a, "backtest": b, "low": float(np.percentile(v, 5)) if n else None, "high": float(np.percentile(v, 95)) if n else None,
                "z": float(s["z"][k][-1]) if n else None}
    result, wins, time = (pair(None, None, k) for k in MEASURES)
    result.update(live=float(y.mean()) if n else None, backtest=float(x.mean()), low=result["low"] / n if n else None, high=result["high"] / n if n else None)
    wins.update(live=float((y > 0).mean()) if n else None, backtest=float((x > 0).mean()), low=wins["low"] / n if n else None, high=wins["high"] / n if n else None)
    hours = (n - 1) if n > 1 else None
    time.update(live=float(s["lines"]["time"][-1] / hours) if hours else None, backtest=float(gap[1:].mean()), low=time["low"] / hours if hours else None,
                high=time["high"] / hours if hours else None)
    slip = slippage(live, theory, step, expected) if theory is not None else None

    def shape(t: pd.DataFrame) -> dict:
        """Average win, average loss and hours in a position. Told side by side, never judged: they do not enter the status."""
        r, held = t["x"].to_numpy(), (t["exit"] - t["entry"]).dt.total_seconds().to_numpy() / 3600
        return {"win": float(r[r > 0].mean()) if (r > 0).any() else None, "loss": float(r[r <= 0].mean()) if (r <= 0).any() else None, "held": float(held.mean()) if len(held) else None}
    return {"shape": {"live": shape(live), "backtest": shape(past)},
            "status": s["status"], "label": STATUS[s["status"]], "why": s["why"], "side": s["side"], "since": s["since"], "say": _say(s, n, need, slip), "trades": n, "backtest_trades": len(x),
            "needed": need["trades"], "needed_beyond": need["beyond"], "enough": bool(need["trades"] and n >= need["trades"]), "horizon": cal["horizon"], "false_alarms": {"out": OUT, "watch": WATCH},
            "bands": {"at": list(range(1, top + 1)), "p5": bands[0], "p25": bands[1], "p50": bands[2], "p75": bands[3], "p95": bands[4],
                      "limit_low": mid - cal["out"] * spread, "limit_high": mid + cal["out"] * spread},
            "live": s["lines"]["result"].tolist(), "times": [t.isoformat() for t in live["exit"]], "tests": {"average": result, "win_rate": wins, "hours_between": time}, "slippage": slip,
            "backtest_period": [past["entry"].iloc[0].isoformat(), past["exit"].iloc[-1].isoformat()]}


WHY = {("result", "below"): "Le résultat est plus bas que ce que le backtest rend possible.", 
       ("result", "above"): "Le résultat est plus haut que ce que le backtest rend possible. Vérifie la taille des positions.",
       ("wins", "below"): "Il y a trop peu de trades gagnants par rapport au backtest.",
       ("wins", "above"): "Il y a trop de trades gagnants par rapport au backtest. Vérifie que les règles sont les mêmes.",
       ("time", "below"): "Les trades arrivent bien plus souvent que dans le backtest.", ("time", "above"): "Les trades arrivent bien moins souvent que dans le backtest."}


def _say(s: dict, n: int, need: dict, slip: dict | None) -> str:
    if s["status"] in ("in", "early"):
        if s["status"] == "early":
            many = "s" if n > 1 else ""
            text = f"{n} trade{many} fermé{many}, c'est trop tôt pour juger." if n else "Aucun trade fermé pour l'instant."
            text += f" Il en faut {EARLY} pour parler d'un compte normal."
        elif need["trades"] is None and need["beyond"]:
            text = f"Rien d'anormal après {n} trades. Le backtest est trop court pour dire si son avantage a disparu."
        elif need["trades"] is None:
            text = "Rien d'anormal. Mais le backtest ne gagne pas en moyenne, il n'y a pas d'avantage à confirmer."
        elif n < need["trades"]:
            text = f"Rien d'anormal après {n} trades. Il en faut environ {need['trades']} pour voir un avantage qui a disparu."
        else:
            text = f"Rien d'anormal après {n} trades. Cela ne garantit pas la suite."
    else:
        text = WHY[s["why"], s["side"]] + (" L'écart peut encore venir du hasard." if s["status"] == "watch" else " Le hasard seul donne un tel écart dans moins de 5% des cas.")
    return text + (" Les entrées réelles sont moins bonnes que celles du backtest." if slip and slip["worse"] else "")
