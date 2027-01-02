"""Paper trading on live bars. No real order is ever sent.

The account is recomputed from its start bar at each refresh with the backtest engine itself,
so live and backtest cannot drift apart.
"""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import costs as costing
from .connectors import CONNECTORS, SourceLimit
from .data import TIMEFRAMES, home, load, names, normalize, rescale, safe_name, save, swap
from .engine import Account, Costs, Result, backtest
from .indicators import CATALOG, Cache
from .rules import holds, within
from .strategy import SIDES, _all, signals, validate

_lock = threading.Lock()
_busy: dict[str, threading.Lock] = {}


def _file():
    return home() / "paper.json"


def sessions() -> dict[str, dict]:
    return json.loads(_file().read_text()) if _file().exists() else {}


def _write(all_: dict) -> None:
    tmp = _file().with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(all_))
    swap(tmp, _file())


def _money(session: dict) -> tuple[Costs, Account]:
    """Sessions opened before the settings were kept only have their cash: they go on with the defaults they started with."""
    m = session.get("money") or {"cash": session.get("cash", 10_000.0)}
    return tuple(cls(**{f.name: m[f.name] for f in fields(cls) if f.name in m}) for cls in (Costs, Account))


def start(spec: dict, connector: str, symbol: str, tf: str, money: dict | None = None) -> str:
    """`money`: the account and costs of the backtest, so the live account follows the very same rules."""
    validate(spec)
    if connector not in CONNECTORS or connector == "demo":
        raise ValueError("choose a live connector")
    if tf not in TIMEFRAMES:
        raise ValueError("unknown timeframe")
    costs, account = _money({"money": money or {}})
    if account.cash <= 0:
        raise ValueError("cash must be positive")
    sid = uuid.uuid4().hex[:10]
    bars = _opening(connector, symbol, tf)
    if (money or {}).get("auto") or (money or {}).get("rates"):
        usual = costing.for_feed(connector, symbol, tf, float(bars["close"].iloc[-1]))
        costs = usual if money.get("auto") else replace(costs, carry=usual.carry)
    save(f"paper-{sid}", bars)
    with _lock:
        all_ = sessions()
        all_[sid] = {"id": sid, "spec": spec, "connector": connector, "symbol": symbol, "tf": tf, "cash": account.cash, "money": {**asdict(costs), **asdict(account)},
                     "created": datetime.now(UTC).isoformat(), "start": bars["timestamp"].iloc[-1].isoformat(), "waits": True}
        _write(all_)
    return sid


def stop(sid: str) -> None:
    with _lock:
        all_ = sessions()
        if sid not in all_:
            raise KeyError("unknown session")
        all_[sid]["stopped"] = datetime.now(UTC).isoformat()
        _write(all_)


def resume(sid: str) -> None:
    """Undoes a stop. The missed bars are read again, so the account is the one it would have been. Orders stay off."""
    with _lock:
        all_ = sessions()
        if sid not in all_:
            raise KeyError("unknown session")
        all_[sid].pop("stopped", None)
        _write(all_)


def _opening(connector: str, symbol: str, tf: str) -> pd.DataFrame:
    """The last 1000 closed bars. A source that rations what is read only gives those the stored series lacks."""
    con, name = CONNECTORS[connector], safe_name(connector, symbol, tf)
    if con.since and name in names() and len(kept := load(name).tail(1000)) == 1000:
        last = kept["timestamp"].iloc[-1]
        if (_now() - last).total_seconds() < 1000 * TIMEFRAMES[tf]:
            new = con.since(symbol, tf, last)
            return normalize(pd.concat([kept, new], ignore_index=True)) if len(new) else kept.reset_index(drop=True)
    return con.fetch(symbol, tf, 1000)


# ---------------------------------------------------------------- when to ask, and what to say about it

WEEK = ("alpaca", "oanda", "topstep", "tradovate", "rithmic")  # sources whose markets all close at the weekend
GRACE = 10     # seconds left to a rationed source to write the bar that has just closed
_asked: dict[str, dict] = {}


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def next_bar(ts: pd.Series, step: int, connector: str = "", symbol: str = "") -> pd.Timestamp:
    """Opening of the bar expected after the last one. With two weeks of bars, the hours this market really keeps are used.
    With less, the weekend from Friday 17:00 to Sunday 17:00 in New York, for the markets known to close. Without any clue, the market never closes."""
    last, one = ts.iloc[-1], pd.Timedelta(seconds=step)
    ahead = pd.date_range(last + one, periods=max(6, 10 * 86400 // step), freq=one)
    past = pd.DatetimeIndex(ts[ts > last - pd.Timedelta(days=28)])
    weeks = (past[-1] - past[0]).total_seconds() / 604800

    def slots(t, tz):
        t = t.tz_convert(tz)
        return t.day_of_week * 86400 + t.hour * 3600 + t.minute * 60
    if weeks >= 2:
        tz = min(("UTC", "America/New_York", "Europe/London"), key=lambda z: slots(past, z).nunique())  # the clock this market follows
        count = pd.Series(slots(past, tz)).value_counts()
        seen = slots(ahead, tz).isin(count[count >= weeks / 2].index)
        return ahead[int(np.argmax(seen))] if seen.any() else ahead[0]
    weekend = connector in WEEK or (connector == "lse" and not symbol.startswith("crypto:"))
    if (past.day_of_week == 5).any() or not (weekend or weeks > 1 and connector != "crypto"):
        return ahead[0]

    def shut(t):
        t = t.tz_convert("America/New_York")
        return (t.day_of_week == 5) | ((t.day_of_week == 4) & (t.hour >= 17)) | ((t.day_of_week == 6) & (t.hour < 17))
    out = shut(ahead) & (True if step >= 86400 else shut(ahead + one - pd.Timedelta(seconds=1)))
    return ahead[int(np.argmin(out))]


def _say_error(e: Exception) -> str:
    if isinstance(e, PermissionError):
        return "Il manque ta clé pour cette source. Ajoute-la dans Connexions."
    if isinstance(e, ValueError):
        return str(e)
    return f"La source ne répond pas ({type(e).__name__}). Le terminal réessaie tout seul."


def poll(key: str, connector: str, symbol: str, tf: str, bars: pd.DataFrame) -> pd.DataFrame | None:
    """The bars closed since the last one, or None when it is not time to ask. One question per closed bar: nothing while the market is closed,
    and longer and longer waits when the bar does not come (20 s, 40 s, up to the length of a bar and 15 min at most, then once an hour)."""
    with _busy.setdefault(f"ask {key}", threading.Lock()):  # the chart, an alert and a session can follow the same series
        return _poll(key, connector, symbol, tf, bars)


def _poll(key: str, connector: str, symbol: str, tf: str, bars: pd.DataFrame) -> pd.DataFrame | None:
    con, step, now = CONNECTORS[connector], TIMEFRAMES[tf], _now()
    last = bars["timestamp"].iloc[-1]
    a = _asked.get(key)
    if a is None or a["last"] != last:
        first = next_bar(bars["timestamp"], step, connector, symbol)
        a = _asked[key] = {"last": last, "next": first, "due": first + pd.Timedelta(seconds=step + (GRACE if con.since else 0)), "tries": 0, "error": None,
                           "read": a["read"] if a else None}
    if now < a["due"]:
        return None
    try:
        if con.since:
            new = con.since(symbol, tf, last)
        else:
            new = con.fetch(symbol, tf, int(min((now - last).total_seconds() / step + 5, 5000)))
            if len(new) and new["timestamp"].iloc[-1] > last:
                if new["timestamp"].iloc[0] > last:
                    raise ValueError("Le terminal est resté fermé trop longtemps pour ce rythme de bougies : il en manque. Démarre une nouvelle session.")
                by = rescale(bars, new)[1]  # what the account has already lived is never rewritten: the new prices come to its scale
                new = new.assign(**{c: new[c] / by for c in ("open", "high", "low", "close")})
        new = new[new["timestamp"] > last]
        a.update(read=now, error=None)
    except Exception as e:  # said on the screen, and asked again later
        a["error"], new = _say_error(e), bars.iloc[:0]
        if isinstance(e, SourceLimit):
            a["due"] = now + pd.Timedelta(seconds=max(20.0, e.wait))
            return new
    if not len(new):
        top = 3600 if a["tries"] >= 12 else min(max(step, 60), 900)
        a.update(due=now + pd.Timedelta(seconds=min(20 * 2 ** min(a["tries"], 10), top)), tries=a["tries"] + 1)
    return new


# ---------------------------------------------------------------- the account

def _level(x) -> float | None:
    """Distance for the next bar. None: requested but not computable yet."""
    v = 0.0 if x is None else float(x[-1])
    return None if np.isnan(v) else v


def account(session: dict, bars: pd.DataFrame) -> tuple[Result, int, tuple, Cache]:
    """The account of a session, its first bar, its signals and its indicators. Signals before the start only warm up the indicators; none of them is traded."""
    first = int((bars["timestamp"] >= pd.Timestamp(session["start"])).to_numpy().argmax())
    cache = Cache(bars)
    target, sl, tp, more = signals(session["spec"], cache)
    target = target.copy()
    target[:first + bool(session.get("waits"))] = 0  # the bar being formed when it was opened has already left its open behind
    return backtest(bars, target, sl, tp, more, *_money(session)), first, (target, sl, tp), cache


def positions(res: Result, sl, tp) -> list[dict]:
    """Every position of the account, closed or open, with the levels it was opened with. `x`: result as a share of the capital at the entry, `r`: in number of risks.
    The result of an open position is what closing it now would give, costs included."""
    out = []
    for raw, t in zip(res.trades, res.trades_table(), strict=True):
        i, side, entry = int(raw[0]), int(raw[2]), float(raw[3])
        stop, goal = (None if x is None or not float(x[i - 1]) > 0 else float(x[i - 1]) for x in (sl, tp))  # distances known at the close before the entry
        still = t["reason"] == "end"  # the engine closes at the last bar; here the trade is still open
        out.append({"state": "open" if still else "closed", "side": side, "entry_time": t["entry_time"], "exit_time": None if still else t["exit_time"], "entry": entry,
                    "exit": None if still else t["exit"], "size": t["size"], "stop": entry - side * stop if stop else None, "goal": entry + side * goal if goal else None,
                    "pnl": t["pnl"], "x": float(t["pnl"] / res.equity[i - 1]), "r": float(t["pnl"] / (stop * t["size"])) if stop and t["size"] else None, "reason": None if still else t["reason"]})
    return out


SAY = {"enter_long": "Achat prévu à l'ouverture de la prochaine bougie.", "enter_short": "Vente prévue à l'ouverture de la prochaine bougie.",
       "exit": "Le signal de sortie est là. La position sera fermée à l'ouverture de la prochaine bougie.",
       "in_position": "Position déjà ouverte. La stratégie la garde.", "no_signal": "Pas de signal. Les conditions d'entrée ne sont pas réunies.",
       "hours": "En dehors des horaires de la stratégie. Le reste des conditions est réuni.", "conflict": "Signal d'achat et de vente en même temps. La stratégie ne fait rien.",
       "warming": "Les indicateurs n'ont pas encore assez de bougies pour se calculer.", "no_stop": "Le signal est là, mais le stop ne peut pas encore être calculé.",
       "short_off": "Signal de vente ignoré. Ce compte ne prend que des achats.", "wait_new": "La dernière position a touché son stop ou son objectif. La stratégie attend un nouveau signal.",
       "ruined": "Le compte est vide. Plus aucune position ne peut être ouverte."}


def decision(session: dict, bars: pd.DataFrame, res: Result, sigs: tuple, cache: Cache) -> dict:
    """What was decided at the last close, and why nothing was done when nothing was done."""
    (target, sl, _), spec, i = sigs, session["spec"], len(bars) - 1
    want, now = int(np.sign(target[i])), next((int(t[2]) for t in res.trades if int(t[7]) == 3), 0)
    met = []
    for side in SIDES[:2]:
        conds = spec.get(side) or []
        if conds:
            hits = [bool(_all([c], cache)[i]) for c in conds]
            timed = [any(isinstance(x, dict) and "ind" in x and CATALOG[x["ind"]].group == "Time" for x in within(c)) for c in conds]
            blind = any(not holds(c, cache)[1][i] for c in conds)
            met.append({"side": side, "met": sum(hits), "of": len(hits), "hours": not all(hits) and all(h or t for h, t in zip(hits, timed, strict=True)), "blind": blind})
    if res.equity[i] <= 0:
        why = "ruined"
    elif want and want < 0 and not _money(session)[1].allow_short:
        why = "exit" if now else "short_off"
    elif now and want == now:
        why = "in_position"
    elif want:
        last = res.trades[-1] if len(res.trades) and not now else None
        since = target[int(last[1]):] if last is not None and int(last[7]) in (1, 2, 4, 5) else None
        stuck = since is not None and int(last[2]) == want and not ((np.sign(since) != want) | (np.abs(since) == 2)).any()
        why = "wait_new" if stuck else "no_stop" if sl is not None and np.isnan(sl[i]) else "enter_long" if want > 0 else "enter_short"
    elif now:
        why = "exit"
    elif len(met) == 2 and all(m["met"] == m["of"] for m in met):
        why = "conflict"
    else:
        why = "hours" if any(m["hours"] for m in met) else "warming" if met and all(m["blind"] for m in met) else "no_signal"
    return {"time": (bars["timestamp"].iloc[i] + pd.Timedelta(seconds=TIMEFRAMES[session["tf"]])).isoformat(), "action": {"enter_long": "buy", "enter_short": "sell", "exit": "close"}.get(why, "none"),
            "reason": why, "say": SAY[why], "conditions": [{k: m[k] for k in ("side", "met", "of")} for m in met]}


STATES = {"stopped": "Session arrêtée", "error": "Source en erreur", "closed": "Marché fermé", "late": "Bougie en retard", "ok": "À jour"}


def health(session: dict, bars: pd.DataFrame, first: int, res: Result, sigs: tuple, cache: Cache) -> dict:
    """Is this session reading its bars, and what does it make of them? Every time is UTC."""
    sid, step, now = session["id"], pd.Timedelta(seconds=TIMEFRAMES[session["tf"]]), _now()
    last, a = bars["timestamp"].iloc[-1], _asked.get(f"paper-{session['id']}") or {}
    nxt = a["next"] if a.get("last") == last else next_bar(bars["timestamp"], TIMEFRAMES[session["tf"]], session["connector"], session["symbol"])
    shut, delay = nxt > now, max(0.0, (now - nxt - step).total_seconds())
    error = None if session.get("stopped") else a.get("error")
    state = "stopped" if session.get("stopped") else "error" if error else "closed" if shut else "late" if delay > max(60.0, 0.5 * step.total_seconds()) else "ok"
    say = {"stopped": "Cette session ne lit plus rien. Reprends-la pour la mettre à jour.", "error": error, "closed": "Le marché est fermé. La lecture reprend à la prochaine bougie.",
           "late": "La dernière bougie attendue n'est pas arrivée. Le marché est peut-être fermé aujourd'hui, ou la source a du retard. Le terminal redemande tout seul.",
           "ok": "La session lit chaque bougie dès qu'elle est fermée."}[state]
    due = a.get("due") if a.get("last") == last else None
    return {"id": sid, "state": state, "label": STATES[state], "say": say, "last_bar": last.isoformat(), "last_close": (last + step).isoformat(),
            "next_bar": nxt.isoformat(), "next_close": (nxt + step).isoformat(),
            "next_read": None if session.get("stopped") else max(due, now).isoformat() if due is not None else (nxt + step).isoformat(),
            "read_at": a["read"].isoformat() if a.get("read") is not None else None,
            "delay": None if session.get("stopped") else round(delay), "market_closed": bool(shut), "bars_read": len(bars) - 1 - first, "decisions": len(bars) - first,
            "entries": len(res.trades), "errors": [error] if error else [], "decision": decision(session, bars, res, sigs, cache)}


def evaluate(session: dict, bars: pd.DataFrame) -> dict:
    res, first, sigs, cache = account(session, bars)
    target, sl, tp = sigs
    rows = positions(res, sl, tp)
    opened = next(({"side": t["side"], "entry": t["entry"], "size": t["size"], "time": t["entry_time"], "stop": t["stop"], "goal": t["goal"], "pnl": t["pnl"], "x": t["x"], "r": t["r"]}
                   for t in rows if t["state"] == "open"), None)
    done = [{**t, "stop": p["stop"], "goal": p["goal"], "r": p["r"]} for t, p in zip(res.trades_table(), rows, strict=True) if t["reason"] != "end"]
    money = _money(session)[1]
    return {**{k: session.get(k) for k in ("id", "connector", "symbol", "tf", "start", "stopped", "cash")}, "name": session["spec"].get("name"),
            "equity": float(res.equity[-1]), "bars": len(bars) - 1 - first, "last_bar": bars["timestamp"].iloc[-1].isoformat(),
            "last_price": float(bars["close"].iloc[-1]), "trades": done,
            "open": opened, "feed": safe_name(session["connector"], session["symbol"], session["tf"]),
            "risk": money.risk, "next_order": int(np.sign(target[-1])) if target[-1] > 0 or money.allow_short else 0,
            "fresh": bool(abs(target[-1]) == 2), "next_stop": _level(sl), "next_goal": _level(tp), "curve": res.equity[first:].tolist(),
            "health": health(session, bars, first, res, sigs, cache)}


def refresh(sid: str) -> dict:
    s = sessions().get(sid)
    if s is None:
        raise KeyError("unknown session")
    with _busy.setdefault(sid, threading.Lock()):  # the screen and the background loop can ask at the same time
        return _refresh(sid, s)


def _refresh(sid: str, s: dict) -> dict:
    name = f"paper-{sid}"
    bars = load(name)
    if not s.get("stopped"):
        new = poll(name, s["connector"], s["symbol"], s["tf"], bars)
        if new is not None and len(new):  # bars already used are never rewritten, even if the source revises them
            bars = normalize(pd.concat([bars, new], ignore_index=True))
            save(name, bars)
        if why := _asked[name]["error"]:
            errors[sid] = why
        else:
            errors.pop(sid, None)
    return evaluate(s, bars)


errors: dict[str, str] = {}


def follow(stop: threading.Event, tick, every: float = 20) -> None:
    """Keeps running sessions up to date while the terminal is open, even when no screen shows them."""
    while not stop.wait(every):
        for sid, s in sessions().items():
            if s.get("stopped") or stop.is_set():
                continue
            try:
                refresh(sid)
                tick(sid)
            except Exception as e:  # one broken session must not stop the others
                errors[sid] = f"{type(e).__name__}, {str(e)[:200]}"
