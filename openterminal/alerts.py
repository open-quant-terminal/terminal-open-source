"""Alerts sent from this computer to the user's own Telegram bot or Discord webhook. Off by default. Nothing here can place an order.

- A rule looks at closed bars only, and speaks at most once per bar.
- What was already said is written on disk before it is sent: a restart never repeats it.
- Two addresses exist: api.telegram.org and a Discord webhook. The user's secrets are checked again at each send, and never appear in an answer, a log or an error.
- One request per channel and per turn of the loop, several messages are grouped: the limits of both services cannot be reached.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from datetime import time as clock
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from . import connectors, data, macro, paper, prop
from .engine import Result, backtest
from .indicators import Cache
from .strategy import _all, signals, validate

CHANNELS = {"telegram": ("Telegram", ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")), "discord": ("Discord", ("DISCORD_WEBHOOK_URL",))}
connectors.EXTRA_KEYS = tuple(dict.fromkeys((*connectors.EXTRA_KEYS, *(k for _, names in CHANNELS.values() for k in names))))  # same file, same rights as the other keys
SHAPES = {"TELEGRAM_BOT_TOKEN": re.compile(r"\d{5,15}:[A-Za-z0-9_-]{30,60}"), "TELEGRAM_CHAT_ID": re.compile(r"-?\d{1,20}|@[A-Za-z]\w{3,40}", re.A),
          "DISCORD_WEBHOOK_URL": re.compile(r"https://(?:discord|discordapp)\.com/api/(?:v\d{1,2}/)?webhooks/\d{10,25}/[A-Za-z0-9_-]{20,120}", re.A)}
WRONG = {"TELEGRAM_BOT_TOKEN": "Ce jeton de bot Telegram n'a pas la bonne forme. Copie celui que donne BotFather.",
         "TELEGRAM_CHAT_ID": "Cet identifiant de discussion n'a pas la bonne forme. C'est un nombre, ou un nom qui commence par @.",
         "DISCORD_WEBHOOK_URL": "Cette adresse n'est pas un webhook Discord. Elle commence par https://discord.com/api/webhooks/."}
HOSTS = {"api.telegram.org", "discord.com", "discordapp.com"}
KINDS = ("signal", "position", "price", "move", "indicator", "prop", "silent", "macro")
WAITS = (15, 60, 180, 600, 1200)   # seconds before each new try
KEEP = 500                         # messages kept in the history
TOO_LATE = timedelta(hours=1)      # a message that could not leave in time says nothing useful any more
WINDOW = 3000                      # bars read by an indicator rule
NEW_YORK = ZoneInfo("America/New_York")

SAY = {
    "fr": {"signal": "Signal {side} : {name}\n{market}. Clôture à {price}.\nLe compte simulé l'exécute à l'ouverture suivante.",
           "open": "Position ouverte ({side}) : {name}\n{market}. Entrée à {price}. Compte simulé.",
           "close": "Position fermée ({side}) : {name}\n{market}. Sortie à {price}. Résultat {pnl}. Compte simulé.",
           "price_up": "{market} passe au-dessus de {level}\nClôture à {price}.", "price_down": "{market} passe sous {level}\nClôture à {price}.",
           "move_up": "{market} prend {moved} en {count} bougies\nClôture à {price}.", "move_down": "{market} perd {moved} en {count} bougies\nClôture à {price}.",
           "indicator": "Condition remplie : {name}\n{market}. Clôture à {price}.",
           "near_day": "Limite de perte du jour proche : {name}\n{used} de la perte permise est utilisée.",
           "hit_day": "Limite de perte du jour atteinte : {name}\nLe compte simulé a dépassé la perte permise.",
           "near_total": "Limite de perte totale proche : {name}\n{used} de la perte permise est utilisée.",
           "hit_total": "Limite de perte totale atteinte : {name}\nLe compte simulé a dépassé la perte permise.",
           "silent": "Plus de données : {market}\n{count} barres manquent depuis {when}. La source est coupée, ou le marché est fermé pour un jour férié.",
           "macro": "Annonce dans {minutes} min : {title}", "held": "Pendant les heures de silence :", "again": "Renvoi, le premier envoi n'a pas été confirmé.",
           "test": "Terminal Open Source : le message de test est bien arrivé.", "buy": "achat", "sell": "vente"},
    "en": {"signal": "{side} signal: {name}\n{market}. Close at {price}.\nThe simulated account fills it at the next open.",
           "open": "Position opened ({side}): {name}\n{market}. Entry at {price}. Simulated account.",
           "close": "Position closed ({side}): {name}\n{market}. Exit at {price}. Result {pnl}. Simulated account.",
           "price_up": "{market} moves above {level}\nClose at {price}.", "price_down": "{market} moves below {level}\nClose at {price}.",
           "move_up": "{market} gains {moved} in {count} bars\nClose at {price}.", "move_down": "{market} loses {moved} in {count} bars\nClose at {price}.",
           "indicator": "Condition met: {name}\n{market}. Close at {price}.",
           "near_day": "Daily loss limit close: {name}\n{used} of the allowed loss is used.",
           "hit_day": "Daily loss limit reached: {name}\nThe simulated account went past the allowed loss.",
           "near_total": "Total loss limit close: {name}\n{used} of the allowed loss is used.",
           "hit_total": "Total loss limit reached: {name}\nThe simulated account went past the allowed loss.",
           "silent": "No more data: {market}\n{count} bars are missing since {when}. The source is down, or the market is closed for a holiday.",
           "macro": "Release in {minutes} min: {title}", "held": "During quiet hours:", "again": "Sent again, the first one was not confirmed.",
           "test": "Terminal Open Source: the test message arrived.", "buy": "buy", "sell": "sell"},
}


class _Hide(logging.Filter):
    """httpx writes each address in its log, and the address of a bot holds its token."""
    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        return "/bot" not in text and "/webhooks/" not in text


logging.getLogger("httpx").addFilter(_Hide())

# ---------------------------------------------------------------- what is kept on disk

_lock = threading.RLock()
_sending = threading.Lock()
errors: dict[str, str] = {}
START = {"enabled": False, "lang": "fr", "quiet": {"on": False, "start": "22:00", "end": "07:00", "tz": ""}, "rules": [], "since": "2000-01-01T00:00:00+00:00"}


def _read(name: str, empty: dict) -> dict:
    f = data.home() / name
    return {**empty, **json.loads(f.read_text())} if f.exists() else json.loads(json.dumps(empty))


def _write(name: str, value: dict) -> None:
    f = data.home() / name
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        json.dump(value, out)
    tmp.replace(f)


def config() -> dict:
    return _read("alerts.json", START)


def _log() -> dict:
    """`seen`: what was already said, with its date. `at`: the last moment each rule has looked at."""
    return _read("alerts_log.json", {"messages": [], "seen": {}, "at": {}})


def connected() -> list[str]:
    return [c for c, (_, names) in CHANNELS.items() if all(map(connectors.has_key, names))]


def set_channel(channel: str, values: dict[str, str]) -> None:
    if channel not in CHANNELS:
        raise ValueError("Choisis Telegram ou Discord.")
    names = CHANNELS[channel][1]
    values = {k: str(values.get(k) or "").strip() for k in names}
    if any(values.values()):  # everything empty: the channel is removed
        for k, v in values.items():
            if not SHAPES[k].fullmatch(v):
                raise ValueError(WRONG[k])
    for k, v in values.items():
        connectors.set_key(k, v)


def settings(enabled: bool | None = None, lang: str | None = None, quiet: dict | None = None) -> dict:
    with _lock:
        c = config()
        if lang is not None:
            if lang not in SAY:
                raise ValueError("Choisis le français ou l'anglais.")
            c["lang"] = lang
        if quiet is not None:
            q = {**c["quiet"], **{k: v for k, v in quiet.items() if k in c["quiet"]}}
            try:
                clock.fromisoformat(q["start"]), clock.fromisoformat(q["end"])
                ZoneInfo(q["tz"] or "UTC")
            except (ValueError, KeyError, OSError):
                raise ValueError("Les heures de silence s'écrivent comme 22:00, avec un fuseau connu.") from None
            c["quiet"] = q
        if enabled is not None:
            if enabled and not connected():
                raise ValueError("Connecte d'abord Telegram ou Discord.")
            if enabled and not c["enabled"]:
                c["since"] = datetime.now(UTC).isoformat()  # what happened while alerts were off is not told
            c["enabled"] = enabled
        _write("alerts.json", c)
        return c


# ---------------------------------------------------------------- rules

def _live(name: str) -> dict:
    """The source of a series that can be read every few seconds without being billed."""
    if name not in data.names():
        raise ValueError("Cette série n'existe pas. Choisis-en une dans tes données.")
    src = data.source(name)
    con = connectors.CONNECTORS.get(src["connector"]) if src else None
    if con is None or not con.every:
        raise ValueError("Cette série ne reçoit pas de prix en direct. Choisis une source en direct dans Connexions.")
    return src


def _number(rule: dict, key: str, default: float, low: float, high: float, why: str) -> float:
    try:
        v = float(rule.get(key, default))
    except (TypeError, ValueError):
        v = float("nan")
    if not low <= v <= high:
        raise ValueError(why)
    return v


def check(rule: dict) -> dict:
    """The rule with only the fields it needs, each one verified."""
    kind = rule.get("kind")
    if kind not in KINDS:
        raise ValueError("Choisis un type d'alerte.")
    r = {"kind": kind, "name": str(rule.get("name") or "").strip()[:120], "on": bool(rule.get("on", True)), "urgent": bool(rule.get("urgent", False)), "once": bool(rule.get("once", False))}
    to = [c for c in rule.get("channels") or [] if c in CHANNELS]
    r["channels"] = to
    sid, known = rule.get("session"), paper.sessions()
    if kind in ("signal", "position", "prop") or (kind == "silent" and sid):
        if sid not in known and not (sid == "*" and kind in ("signal", "position")):
            raise ValueError("Choisis une stratégie suivie en direct.")
        r["session"] = sid
    elif kind != "macro":
        _live(str(rule.get("dataset")))
        r["dataset"] = rule["dataset"]
    if kind == "price":
        r["level"] = _number(rule, "level", -1, 1e-12, 1e12, "Le niveau de prix doit être un nombre positif.")
        r["way"] = rule.get("way", "both")
        if r["way"] not in ("up", "down", "both"):
            raise ValueError("Le sens est vers le haut, vers le bas, ou les deux.")
    elif kind == "move":
        r["share"] = _number(rule, "share", 0.03, 0.001, 0.9, "Le mouvement se situe entre 0.1% et 90%.")
        r["bars"] = int(_number(rule, "bars", 24, 1, 500, "Le nombre de bougies se situe entre 1 et 500."))
    elif kind == "indicator":
        r["conds"] = validate({"long": rule.get("conds") or []})["long"]
    elif kind == "prop":
        names = {f.name for f in fields(prop.Rules)}
        r["rules"] = {k: v for k, v in (rule.get("rules") or {}).items() if k in names}
        prop.Rules(**{**r["rules"], "targets": tuple(r["rules"].get("targets", ()))})
        r["share"] = _number(rule, "share", 0.8, 0.1, 0.99, "Le seuil se situe entre 10% et 99% de la perte permise.")
    elif kind == "silent":
        r["bars"] = int(_number(rule, "bars", 3, 2, 500, "Le nombre de barres manquantes se situe entre 2 et 500."))
    elif kind == "macro":
        r["minutes"] = int(_number(rule, "minutes", 15, 1, 1440, "Le délai se situe entre 1 et 1440 minutes."))
        r["high"], r["words"] = bool(rule.get("high", True)), str(rule.get("words") or "").strip()[:200]
    return r


def add(rule: dict, now: datetime | None = None) -> dict:
    """Nothing that happened before the rule was made is ever told."""
    r = {**check(rule), "id": uuid.uuid4().hex[:10], "created": (now or datetime.now(UTC)).isoformat()}
    with _lock:
        c = config()
        if len(c["rules"]) >= 100:
            raise ValueError("100 alertes au maximum. Retires-en une d'abord.")
        c["rules"].append(r)
        _write("alerts.json", c)
    return r


def change(rid: str, on: bool | None = None, remove: bool = False) -> None:
    with _lock:
        c = config()
        if rid not in {r["id"] for r in c["rules"]}:
            raise KeyError("unknown alert")
        again = {"created": datetime.now(UTC).isoformat()} if on else {}  # what happened while it was off is not told
        c["rules"] = [{**r, "on": r["on"] if on is None else on, **again} if r["id"] == rid else r for r in c["rules"] if not (remove and r["id"] == rid)]
        _write("alerts.json", c)
    errors.pop(rid, None)


# ---------------------------------------------------------------- what happened

@dataclass(frozen=True)
class Event:
    key: str          # said once, whatever happens
    at: datetime      # when it could be known: the close of the bar
    say: str
    args: dict
    good_for: timedelta = timedelta(minutes=30)  # past that, it is written in the history and not sent


def _num(x: float, lang: str) -> str:
    s = f"{x:,.6g}" if abs(x) < 1e5 else f"{x:,.2f}"
    return s.replace(",", " ").replace(".", ",") if lang == "fr" else s


def _side(x: float) -> str:
    return "buy" if x > 0 else "sell"


def _market(s: dict) -> str:
    return f"{s['symbol']} {s['tf']}"


_next: dict[str, tuple[float, float]] = {}


def _update(name: str, src: dict, now: datetime) -> None:
    """Adds the bars closed since the last one, as the live chart does. An answer without news makes the next question wait longer."""
    if connectors.CONNECTORS[src["connector"]].since:  # a rationed source: one question per closed bar, shared with the chart, none while the market is closed
        a = paper._asked.get(name)
        if not a or a["last"] != pd.Timestamp(data.extent(name)[2]) or paper._now() >= a["due"]:
            stored = data.load(name)
            new = paper.poll(name, src["connector"], src["symbol"], src["tf"], stored)
            if new is not None and len(new):
                data.save(name, data.normalize(pd.concat([stored, new], ignore_index=True)))
        if why := paper._asked[name]["error"]:
            raise ValueError(why)
        return
    step, last = data.TIMEFRAMES[src["tf"]], pd.Timestamp(data.extent(name)[2])
    behind = (now - last).total_seconds() / step
    due, wait = _next.get(name, (0.0, 0.0))
    if behind < 2 or time.monotonic() < due:
        return
    con = connectors.CONNECTORS[src["connector"]]
    base = max(20.0, con.every, step / 60)
    wait = min(max(base, wait * 2), max(base, 900.0))
    _next[name] = (time.monotonic() + wait, wait)
    new = con.fetch(src["symbol"], src["tf"], int(min(behind + 5, 5000)))
    new = new[new["timestamp"] > last]
    if len(new):
        data.save(name, data.normalize(pd.concat([data.load(name), new], ignore_index=True)))
        _next[name] = (time.monotonic() + base, base)


def _account(session: dict, bars: pd.DataFrame) -> tuple[Result, int]:
    """The account of the paper session, bar by bar, with its best and worst points."""
    first = int((bars["timestamp"] >= pd.Timestamp(session["start"])).to_numpy().argmax())
    target, sl, tp = signals(session["spec"], Cache(bars))
    target = target.copy()
    target[:first] = 0
    return backtest(bars, target, sl, tp, *paper._money(session)), first


def used(res: Result, first: int, rules: prop.Rules) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share of the allowed loss used at the worst point of each bar since `first`: total, of the day, and the days. 1 = the limit is reached.
    Days are UTC days, as in the prop simulation. A trailing floor uses the best point of the same bar: the pessimistic reading."""
    cash = res.equity[0]
    eq, low, high = (x[first:] / cash for x in (res.equity, res.worst, res.equity if res.best is None else res.best))
    day = res.timestamps.iloc[first:].dt.floor("D").to_numpy()
    new = np.r_[True, day[1:] != day[:-1]]
    before = np.r_[1.0, eq[:-1]]
    base = before[np.maximum.accumulate(np.where(new, np.arange(len(eq)), 0))]  # equity at the start of the day
    if rules.drawdown == "static":
        floor = np.full(len(eq), 1 - rules.max_loss)
    else:
        peak = np.maximum.accumulate(base if rules.drawdown == "trailing_eod" else np.maximum(high, before))
        floor = np.minimum(np.maximum(peak, 1.0) - rules.max_loss, np.inf if rules.lock is None else 1 + rules.lock)
    total = 1 - (low - floor) / rules.max_loss
    return total, (base - low) / rules.daily_loss if rules.daily_loss else np.zeros(len(eq)), day


def missing(ts: pd.Series, step: int, now: datetime) -> int:
    """Bars that should have come since the last one, judging by the hours this market kept over the last four weeks."""
    last = ts.iloc[-1]
    past = ts[ts > last - pd.Timedelta(days=28)]
    wait = pd.date_range(last + pd.Timedelta(seconds=step), min(pd.Timestamp(now), last + pd.Timedelta(days=10)) - pd.Timedelta(seconds=step), freq=f"{step}s")
    if not len(wait):
        return 0

    def slots(t, tz):
        t = pd.DatetimeIndex(t).tz_convert(tz)
        return t.day_of_week * 86400 + t.hour * 3600 + t.minute * 60
    weeks = (past.iloc[-1] - past.iloc[0]).total_seconds() / 604800
    if weeks < 1:
        return int(((wait.day_of_week < 5) | (past.dt.day_of_week == 5).any()).sum())
    tz = min(("UTC", "America/New_York"), key=lambda z: slots(past, z).nunique())  # the clock this market follows
    count = slots(past, tz).value_counts()
    return int(slots(wait, tz).isin(count[count >= weeks / 2].index).sum())


def _sessions(rule: dict) -> list[dict]:
    return [s for sid, s in paper.sessions().items() if rule["session"] in ("*", sid) and not s.get("stopped")]


def _bars(name: str, tf: str, since: datetime) -> pd.DataFrame | None:
    """None when no bar has closed since: the file is not even opened."""
    if name not in data.names() or pd.Timestamp(data.extent(name)[2]) + pd.Timedelta(seconds=data.TIMEFRAMES[tf]) <= since:
        return None
    return data.load(name)


def look(rule: dict, now: datetime, since: Callable[[str], datetime]) -> tuple[list[Event], dict[str, datetime]]:
    """What the rule has to say, and up to when it has looked, per series."""
    kind, out, seen = rule["kind"], [], {}
    if kind == "macro":
        words = [w for w in re.split(r"[,\s]+", rule["words"].lower()) if w]
        for e in _calendar(now):
            t = datetime.fromisoformat(e["time"])
            left = (t - now).total_seconds() / 60
            if not e.get("all_day") and 0 < left <= rule["minutes"] and (e.get("high") or not rule["high"]) and (not words or any(w in e["title"].lower() for w in words)):
                out.append(Event(f"{e['time']}|{e['title']}", now, "macro", {"minutes": max(1, round(left)), "title": e["title"][:200]}))
        return out, seen
    if "session" in rule:
        for s in _sessions(rule):
            name, step = f"paper-{s['id']}", pd.Timedelta(seconds=data.TIMEFRAMES[s["tf"]])
            head = {"name": rule["name"] or str(s["spec"].get("name", "?")), "market": _market(s)}
            if kind == "silent":
                out += _silence(name, s, rule, head, now)
                continue
            from_ = since(s["id"])
            bars = _bars(name, s["tf"], from_)
            if bars is None:
                continue
            fresh_for = max(2 * step, pd.Timedelta(minutes=30))
            end = (bars["timestamp"].iloc[-1] + step).to_pydatetime()
            seen[s["id"]] = end
            if kind == "prop":
                res, first = _account(s, bars)
                total, daily, day = used(res, first, prop.Rules(**{**rule["rules"], "targets": tuple(rule["rules"].get("targets", ()))}))
                new = ((res.timestamps.iloc[first:] + step) > from_).to_numpy()
                for which, x in (("total", total), ("day", daily)):
                    for i in np.flatnonzero(new & (x >= rule["share"])):
                        level = "hit" if x[i] >= 1 else "near"
                        key = f"{s['id']}|{level}|{which}" + ("" if level == "hit" and which == "total" else f"|{str(day[i])[:10]}")
                        out.append(Event(key, (res.timestamps.iloc[first + i] + step).to_pydatetime(), f"{level}_{which}", {**head, "used": f"{100 * min(1, x[i]):.0f}%"}, fresh_for))
                continue
            v = paper.evaluate(s, bars)
            if kind == "signal":
                if v["fresh"] and v["next_order"]:
                    out.append(Event(f"{s['id']}|{v['last_bar']}", end, "signal", {**head, "side": _side(v["next_order"]), "price": v["last_price"]}, fresh_for))
                continue
            rows = [("open", t["entry_time"], t["side"], t["entry"], None) for t in v["trades"]] + [("close", t["exit_time"], t["side"], t["exit"], t["pnl"]) for t in v["trades"]]
            if v["open"]:
                rows.append(("open", v["open"]["time"], v["open"]["side"], v["open"]["entry"], None))
            for say, when, side, price, pnl in rows:
                at = (pd.Timestamp(when) + step).to_pydatetime()
                if at > from_:
                    out.append(Event(f"{s['id']}|{say}|{when}|{side}", at, say, {**head, "side": _side(side), "price": price, "pnl": pnl}, fresh_for))
        return sorted(out, key=lambda e: e.at), seen
    name = rule["dataset"]
    src = _live(name)
    head = {"name": rule["name"] or "?", "market": _market(src)}
    trouble = None
    try:
        _update(name, src, now)
    except Exception as e:  # the silence is the subject of one rule, and an error for the others
        trouble = e
    if kind == "silent":
        return _silence(name, src, rule, head, now), seen
    if trouble:
        raise trouble
    step, from_ = pd.Timedelta(seconds=data.TIMEFRAMES[src["tf"]]), since(name)
    bars = _bars(name, src["tf"], from_)
    if bars is None:
        return out, seen
    bars = bars.tail(WINDOW).reset_index(drop=True)
    close, end = bars["close"].to_numpy(), bars["timestamp"] + step
    if kind == "price":
        before, level = np.r_[np.nan, close[:-1]], rule["level"]
        up, down = (before <= level) & (close > level), (before >= level) & (close < level)
        hit = (up & (rule["way"] != "down")) | (down & (rule["way"] != "up"))
    elif kind == "move":
        n = rule["bars"]
        change = np.full(len(close), np.nan)
        change[n:] = close[n:] / close[:-n] - 1
        on, up = np.abs(change) >= rule["share"], change > 0
        hit = on & ~(np.r_[True, on[:-1]] & (up == np.r_[False, up[:-1]]))  # said when it becomes true, or turns over
        hit[:n + 1] = False
    else:
        on = _all(rule["conds"], Cache(bars))
        hit, up = on & ~np.r_[True, on[:-1]], on  # said when it becomes true, not on every bar where it stays true
    for i in np.flatnonzero(hit & (end > from_).to_numpy()):
        extra = {"moved": f"{100 * abs(change[i]):.1f}%", "count": rule["bars"]} if kind == "move" else {}
        out.append(Event(f"{name}|{end.iloc[i].isoformat()}", end.iloc[i].to_pydatetime(), "indicator" if kind == "indicator" else f"{kind}_{'up' if up[i] else 'down'}",
                         {**head, "price": close[i], "level": rule.get("level"), **extra}, max(2 * step, pd.Timedelta(minutes=30))))
    seen[name] = end.iloc[-1].to_pydatetime()
    return out, seen


def _silence(name: str, src: dict, rule: dict, head: dict, now: datetime) -> list[Event]:
    step, last = data.TIMEFRAMES[src["tf"]], pd.Timestamp(data.extent(name)[2])
    if (now - last).total_seconds() < (rule["bars"] + 1) * step:
        return []
    n = missing(data.load(name)["timestamp"], step, now)
    return [Event(f"{name}|{last.isoformat()}", now, "silent", {**head, "count": n, "when": f"{last:%Y-%m-%d %H:%M} UTC"})] if n >= rule["bars"] else []


_events: dict = {"at": None, "rows": []}


def _calendar(now: datetime) -> list[dict]:
    if _events["at"] is None or abs((now - _events["at"]).total_seconds()) > 900:
        _events.update(at=now, rows=macro.calendar(0, 2)["events"])
    return _events["rows"]


# ---------------------------------------------------------------- sending

def _transport() -> httpx.BaseTransport:
    return httpx.HTTPTransport(retries=0)


def _only(request: httpx.Request) -> None:
    if request.url.host not in HOSTS or request.url.scheme != "https":
        raise ValueError("address not allowed")


@dataclass(frozen=True)
class Answer:
    ok: bool
    error: str = ""
    wait: float | None = None  # seconds asked by the service, 0 = our own delay, None = trying again is useless
    unsure: bool = False       # it may have arrived


def send(channel: str, text: str) -> Answer:
    """One request. The reasons are written here, never copied from an exception: some hold the address."""
    names = CHANNELS[channel][1]
    try:
        secret = {k: connectors.get_key(k) for k in names}
    except PermissionError:
        return Answer(False, f"{CHANNELS[channel][0]} n'est pas connecté.")
    for k, v in secret.items():  # the keys file can be edited by hand
        if not SHAPES[k].fullmatch(v):
            return Answer(False, WRONG[k])
    if channel == "telegram":
        url, body = f"https://api.telegram.org/bot{secret[names[0]]}/sendMessage", {"chat_id": secret[names[1]], "text": text[:4000], "disable_web_page_preview": True}
    else:
        url, body = secret[names[0]], {"content": text[:2000], "allowed_mentions": {"parse": []}}
    try:
        with httpx.Client(transport=_transport(), timeout=10, follow_redirects=False, event_hooks={"request": [_only]}) as http:
            r = http.post(url, json=body)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
        return Answer(False, "Pas de connexion internet, ou service injoignable.", 0)
    except httpx.HTTPError:
        return Answer(False, "Le service n'a pas confirmé l'envoi.", 0, unsure=True)
    if r.is_success:
        return Answer(True)
    if r.status_code == 429:
        try:
            d = r.json()
            wait = float(d.get("retry_after") or (d.get("parameters") or {}).get("retry_after") or r.headers.get("retry-after") or 30)
        except (ValueError, AttributeError, TypeError):
            wait = 30.0
        return Answer(False, "Trop de messages. Le service demande d'attendre.", min(max(wait, 1.0), 3600.0))
    if r.status_code >= 500:
        return Answer(False, "Le service est en panne.", 0, unsure=True)
    if channel == "discord":
        return Answer(False, "Discord refuse ce webhook. Crées-en un nouveau dans les réglages du salon.")
    if r.status_code in (401, 404):
        return Answer(False, "Telegram refuse ce jeton. Vérifie celui que donne BotFather.")
    if r.status_code == 403:
        return Answer(False, "Le bot ne peut pas t'écrire. Ouvre une discussion avec lui et envoie-lui un message.")
    return Answer(False, "Telegram ne trouve pas cette discussion. Écris d'abord un message à ton bot, puis vérifie l'identifiant.")


_last: dict[str, float] = {}


def test(channel: str) -> dict:
    """The button of the screen: one message now, even when alerts are off. Kept in the history."""
    if channel not in connected():
        raise ValueError("Connecte d'abord Telegram ou Discord.")
    if time.monotonic() - _last.get(channel, -1e9) < 5:
        raise ValueError("Attends quelques secondes avant un nouveau test.")
    _last[channel] = time.monotonic()
    text, now = SAY[config()["lang"]]["test"], datetime.now(UTC).isoformat()
    a = send(channel, text)
    with _lock:
        log = _log()
        log["messages"].append({"id": uuid.uuid4().hex[:10], "rule": None, "kind": "test", "text": text, "at": now, "made": now, "urgent": True,
                                "to": {channel: {"state": "sent" if a.ok else "failed", "tries": 1, "error": a.error, "when": now}}})
        _write("alerts_log.json", log)
    return {"ok": a.ok, "error": a.error or None}


def quiet(q: dict, now: datetime) -> bool:
    if not q["on"]:
        return False
    t = now.astimezone(ZoneInfo(q["tz"]) if q["tz"] else None).time()
    a, b = clock.fromisoformat(q["start"]), clock.fromisoformat(q["end"])
    return a <= t < b if a <= b else t >= a or t < b


def _text(e: Event, lang: str) -> str:
    args = {k: _num(v, lang) if isinstance(v, (float, np.floating)) else SAY[lang][v] if k == "side" else v for k, v in e.args.items()}
    text = SAY[lang][e.say].format(**args)
    return (text[0].upper() + text[1:])[:600]


def _collect(c: dict, now: datetime) -> None:
    for rule in c["rules"]:
        if not rule["on"]:
            continue
        marks = _log()["at"]
        born = max(datetime.fromisoformat(rule["created"]), datetime.fromisoformat(c["since"]))
        try:
            found, looked = look(rule, now, lambda x, m=marks, r=rule, b=born: max(b, datetime.fromisoformat(m.get(f"{r['id']}|{x}", b.isoformat()))))
            errors.pop(rule["id"], None)
        except Exception as e:  # one broken source must not stop the others
            errors[rule["id"]] = str(e)[:200] if isinstance(e, (ValueError, PermissionError, KeyError)) else type(e).__name__
            continue
        if not found and not looked:
            continue
        with _lock:
            log = _log()
            before = {k: log["at"].get(k) for k in (f"{rule['id']}|{x}" for x in looked)}
            for e in found:
                key = f"{rule['id']}|{e.key}"
                if key in log["seen"]:
                    continue
                log["seen"][key] = now.isoformat()
                late = now - e.at > e.good_for
                to = [x for x in connected() if not rule["channels"] or x in rule["channels"]]
                log["messages"].append({"id": uuid.uuid4().hex[:10], "rule": rule["id"], "kind": rule["kind"], "text": _text(e, c["lang"]), "at": e.at.isoformat(), "made": now.isoformat(),
                                        "urgent": rule["urgent"], "to": {x: {"state": "late" if late else "waiting", "tries": 0, "error": "", "when": now.isoformat()} for x in to}})
                if rule.get("once") and to and not late:  # told, then silent until it is switched on again
                    change(rule["id"], on=False)
                    break
            log["at"].update({f"{rule['id']}|{x}": t.isoformat() for x, t in looked.items()})
            if found or before != {k: log["at"].get(k) for k in before}:
                old = (now - timedelta(days=60)).isoformat()
                log["seen"] = dict(list({k: v for k, v in log["seen"].items() if v > old}.items())[-20_000:])
                log["messages"] = log["messages"][-KEEP:]
                _write("alerts_log.json", log)


def _deliver(c: dict, now: datetime) -> None:
    silence = quiet(c["quiet"], now)
    for ch in connected():
        with _lock:
            log = _log()
            due, changed = [], False
            for m in log["messages"]:
                s = m["to"].get(ch)
                if not s or s["state"] not in ("waiting", "held") or s["when"] > now.isoformat():
                    continue
                if silence and not m["urgent"]:
                    changed |= s["state"] != "held"
                    s["state"] = "held"
                elif s["state"] == "waiting" and now - datetime.fromisoformat(m["made"]) > TOO_LATE:
                    s.update(state="failed", error=s["error"] or "Le message n'a pas pu partir à temps.")
                    changed = True
                elif len(due) < 10 and sum(len(x["text"]) + 2 for x in due) + len(m["text"]) < 1700:
                    due.append(m)
            words, parts = SAY[c["lang"]], [m["text"] for m in due]
            if any(m["to"][ch]["state"] == "held" for m in due):
                parts.insert(0, words["held"])
            if any(m["to"][ch].get("unsure") for m in due):
                parts.insert(0, words["again"])
            for m in due:  # written before the request: if the computer stops now, the message is not sent twice
                m["to"][ch].update(state="sending", tries=m["to"][ch]["tries"] + 1)
            if due or changed:
                _write("alerts_log.json", log)
        if not due:
            continue
        a = send(ch, "\n\n".join(parts))
        _last[ch] = time.monotonic()
        ids = {m["id"] for m in due}
        with _lock:
            log = _log()
            for m in log["messages"]:
                if m["id"] not in ids:
                    continue
                s = m["to"][ch]
                s["error"], s["when"] = a.error, now.isoformat()
                if a.ok:
                    s["state"] = "sent"
                elif a.wait is None or s["tries"] > len(WAITS):
                    s["state"] = "failed"
                else:
                    s.update(state="waiting", unsure=a.unsure or s.get("unsure", False), when=(now + timedelta(seconds=max(a.wait, WAITS[s["tries"] - 1]))).isoformat())
            _write("alerts_log.json", log)


def turn(now: datetime | None = None) -> None:
    """One look at every rule, then at most one request per channel."""
    c = config()
    if not c["enabled"] or not connected():
        return
    now = now or datetime.now(UTC)
    with _sending:
        if c["rules"]:
            _collect(c, now)
        _deliver(c, now)


def recover() -> None:
    """A message that was leaving when the terminal stopped: nobody knows if it arrived, so it is not sent again."""
    with _lock:
        log = _log()
        lost = [s for m in log["messages"] for s in m["to"].values() if s["state"] == "sending"]
        for s in lost:
            s.update(state="unknown", error="Le terminal s'est arrêté pendant l'envoi.")
        if lost:
            _write("alerts_log.json", log)


def follow(stop: threading.Event, every: float = 10) -> None:
    recover()
    while not stop.wait(every):
        try:
            turn()
            errors.pop("loop", None)
        except Exception as e:
            errors["loop"] = type(e).__name__


def history(limit: int = 200) -> list[dict]:
    return [{**m, "to": {c: {k: s[k] for k in ("state", "tries", "error", "when")} for c, s in m["to"].items()}} for m in reversed(_log()["messages"][-limit:])]


def overview() -> dict:
    """Never a secret, not even a part of it: only whether it is there."""
    c, log = config(), _log()
    last = {m["rule"]: m["made"] for m in log["messages"]}
    return {"enabled": c["enabled"], "lang": c["lang"], "quiet": c["quiet"], "kinds": KINDS, "error": errors.get("loop"),
            "channels": [{"id": k, "label": label, "set": k in connected(), "mask": "••••••••" if k in connected() else "", "keys": names} for k, (label, names) in CHANNELS.items()],
            "rules": [{**r, "error": errors.get(r["id"]), "last": last.get(r["id"])} for r in c["rules"]],
            "waiting": sum(s["state"] in ("waiting", "held") for m in log["messages"] for s in m["to"].values())}
