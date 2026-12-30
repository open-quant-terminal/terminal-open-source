"""Live against backtest: a paper session or a journal, next to the trades the same rules made before."""
from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel, Field

from .. import alerts, connectors, corridor, data, journal, library, paper, robust
from ..api import Money, Reply, cache_for, submit
from ..strategy import run

router = APIRouter()


class Compare(BaseModel):
    kind: Literal["paper", "journal"]
    id: str
    dataset: str | None = None                    # where the backtest runs. None for a paper session: its own market, found among the stored series
    spec: dict | None = None                      # journal only: a paper session has its own rules, account and costs
    money: Money = Money()
    part: Literal["all", "unseen"] = "all"        # unseen: only the last 30% of the backtest, when the rules were chosen on the rest
    cash: float = Field(10_000, gt=0)             # journal: capital of the account
    factor: float = Field(1, gt=0, le=1000)       # journal: 2 when positions were half those of the backtest
    symbol: str | None = None


def _rows(res) -> list[dict]:
    return [{**t, "x": float(x)} for t, x in zip(res.trades_table(), robust.shares(res), strict=True) if t["reason"] != "end"]


def _before(s: dict, dataset: str) -> int:
    """Trades the rules of the session close on this series before it starts."""
    costs, account = paper._money(s)
    res, start = run(s["spec"], cache_for(dataset), costs, account), pd.Timestamp(s["start"])
    first = int((cache_for(dataset).df["timestamp"] < start).sum())  # bars before the session
    return int(((res.trades[:, 1] < first) & (res.trades[:, 7] != 3)).sum()) if len(res.trades) else 0


def _match(s: dict) -> tuple[str | None, int]:
    """The stored series a session is compared with: its own market if it holds enough trades, else the same asset from another source."""
    own, asset, near = (s["connector"], s["symbol"], s["tf"]), library.identify(s["connector"], s["symbol"])[0], []
    for name in data.names():
        if name.startswith("paper-"):
            continue
        n = library.nature(name)
        if (n["connector"], n["symbol"], n["tf"]) == own:
            near.insert(0, name)
        elif asset and n["asset"] == asset and n["tf"] == s["tf"]:
            near.append(name)
    best: tuple[str | None, int] = (None, 0)
    for name in near:
        try:
            k = _before(s, name)
        except ValueError:
            continue
        if k >= corridor.MIN_BACKTEST:
            return name, k
        if best[0] is None or k > best[1]:
            best = name, k
    return best


@router.post("/api/jobs/corridor/{sid}")
def history(sid: str):
    """Loads by itself the history a session is judged with: first from its own source, then from another one that quotes the same asset."""
    s = paper.sessions().get(sid)
    if s is None:
        raise KeyError("unknown session")

    def work(tell):
        asset = library.identify(s["connector"], s["symbol"])[0]
        free = [(e.connector, e.symbol) for e in library.ENTRIES.values() if asset and library.identify(e.connector, e.symbol)[0] == asset and s["tf"] in library.SOURCES[e.connector][2]]
        free.sort(key=lambda x: ("binancearchive", "crypto", "hyperliquid", "dukascopy", "yahoo").index(x[0]))
        todo, said, got = [(s["connector"], s["symbol"]), *(x for x in free if x != (s["connector"], s["symbol"]))][:4], [], _match(s)
        for i, (c, symbol) in enumerate(todo):
            if got[1] >= corridor.MIN_BACKTEST:
                break
            label = connectors.CONNECTORS[c].label if c in connectors.CONNECTORS else c
            tell(int(100 * i / len(todo)), stage="history", live={"source": label, "symbol": symbol})
            if c == "lse" or not connectors.deepest(c, symbol):  # a source that bills or rations what is read is never asked alone
                said.append(f"{label} compte ce qui est lu. Charge toi-même l'historique dans Connexions.")
                continue
            try:
                library.install(c, symbol, s["tf"], library.BARS[s["tf"]], lambda x, i=i: tell(int(100 * (i + min(1.0, float(x))) / len(todo))))
            except Exception as e:  # said, the next source is asked
                said.append(f"{label} n'a pas répondu ({type(e).__name__}).")
                continue
            got = _match(s)
        return {"dataset": got[0], "trades": got[1], "enough": got[1] >= corridor.MIN_BACKTEST, "notes": said}
    return submit("corridor", 100, work)


def follow(sid: str, dataset: str | None = None) -> dict:
    """The positions of a session, the open one included, each next to the trade of the backtest on the same bars.
    The backtest of these days started long before the session: it may already hold a position when the session opens, so the two can differ at first."""
    s = paper.sessions().get(sid)
    if s is None:
        raise KeyError("unknown session")
    view = paper.refresh(sid)  # asks the source only when a bar has closed
    bars, step = data.load(f"paper-{sid}"), pd.Timedelta(seconds=data.TIMEFRAMES[s["tf"]])
    res, _, (_, sl, tp), _ = paper.account(s, bars)
    rows, start, source, theory, seen = paper.positions(res, sl, tp), pd.Timestamp(s["start"]), None, [], None
    if dataset and dataset in data.names():
        past = data.load(dataset)
        same = (connectors.origin(dataset) or {}).items() >= {k: s[k] for k in ("connector", "symbol", "tf")}.items()
        if same:  # the stored series may stop before the session: its own bars go on from there
            past = data.normalize(pd.concat([past.tail(6000), bars[bars["timestamp"] > past["timestamp"].iloc[-1]]], ignore_index=True))
        past = past[past["timestamp"] <= bars["timestamp"].iloc[-1]].reset_index(drop=True)
        if len(past) and past["timestamp"].iloc[-1] > start and past["timestamp"].diff().median() == step:
            source = "same" if same else "other"
            seen = past["timestamp"].iloc[-1]
            past = past[past["timestamp"] >= start - 5000 * step].reset_index(drop=True)
            test, _, (_, a, b), _ = paper.account({**s, "start": past["timestamp"].iloc[0].isoformat()}, past)
            theory = [t for t in paper.positions(test, a, b) if t["exit_time"] is None or pd.Timestamp(t["exit_time"]) > start]
    end = pd.Timestamp(theory[-1]["entry_time"]) if theory else None

    def frame(x):
        return pd.DataFrame({"entry": pd.to_datetime([t["entry_time"] for t in x], utc=True, format="ISO8601"), "side": [t["side"] for t in x]})
    pairs, alone = corridor.twins(frame(rows), frame(theory), step.total_seconds()) if rows and theory else ([], set(range(len(theory))))
    link = dict(pairs)
    keys = ("state", "entry_time", "exit_time", "side", "entry", "exit", "stop", "goal", "pnl", "x", "r", "reason")
    out = [{"n": i + 1, **t, "twin": {k: theory[link[i]][k] for k in keys} if i in link else None,
            "match": "same" if i in link else "none" if source is None or pd.Timestamp(t["entry_time"]) > seen else "extra"} for i, t in enumerate(rows)]
    held = [(pd.Timestamp(theory[j]["entry_time"]), theory[j]["exit_time"]) for j in alone if pd.Timestamp(theory[j]["entry_time"]) <= start]
    for t in out:  # the backtest was already in a position when the session opened: it could not take this one
        if t["match"] == "extra" and any(a <= pd.Timestamp(t["entry_time"]) and (b is None or pd.Timestamp(t["entry_time"]) <= pd.Timestamp(b)) for a, b in held):
            t["match"] = "held"
    closed, live = [t for t in out if t["state"] == "closed"], next((t for t in out if t["state"] == "open"), None)
    before = sum(pd.Timestamp(theory[j]["entry_time"]) <= start for j in alone)
    cash = float(res.equity[0])
    return {"id": sid, "name": view["name"], "symbol": s["symbol"], "tf": s["tf"], "start": s["start"], "stopped": s.get("stopped"), "last_bar": view["last_bar"], "last_price": view["last_price"],
            "positions": out[::-1], "open": live, "counts": {"closed": len(closed), "open": int(live is not None),
                                              "won": sum(t["pnl"] > 0 for t in closed), "lost": sum(t["pnl"] <= 0 for t in closed)},
            "result": {"cash": cash, "closed": sum(t["pnl"] for t in closed), "open": live["pnl"] if live else 0.0, "total": float(res.equity[-1]) - cash, "share": float(res.equity[-1]) / cash - 1},
            "backtest": {"source": source, "trades": len(theory), "matched": len(pairs), "extra": sum(t["match"] == "extra" for t in out), "missed": len(alone) - before, "already_open": before,
                         "last_entry": end.isoformat() if end is not None else None}, "health": view["health"]}


@router.get("/api/paper/{sid}/positions")
def positions(sid: str, dataset: str | None = None):
    return Reply(follow(sid, dataset))


@router.post("/api/corridor")
def compare(q: Compare):
    now, notes, track = None, [], None
    if q.kind == "paper":
        s = paper.sessions().get(q.id)
        if s is None:
            raise KeyError("unknown session")
        spec, (costs, account), start = s["spec"], paper._money(s), pd.Timestamp(s["start"])
        if q.dataset is None:
            q.dataset, seen = _match(s)
            if seen < corridor.MIN_BACKTEST:
                return Reply({**follow(q.id, q.dataset), "status": None, "dataset": q.dataset, "seen": seen, "least": corridor.MIN_BACKTEST})
        # position by position on the market of the session itself, even when the corridor needs the longer history of another source
        own = {k: s[k] for k in ("connector", "symbol", "tf")}.items()
        track = follow(q.id, next((n for n in data.names() if not n.startswith("paper-") and (connectors.origin(n) or {}).items() >= own), q.dataset))
        res, _ = alerts._account(s, data.load(f"paper-{q.id}"))
        live = corridor.table(_rows(res)) if len(res.trades) and _rows(res) else None
        now = None if s.get("stopped") else pd.Timestamp(track["last_bar"])  # a source that is late is not a strategy that is silent
        notes.append("Compte simulé. Les prix d'exécution sont ceux du moteur, il n'y a donc pas de glissement à mesurer.")
    else:
        if not q.spec:
            raise ValueError("Choisis la stratégie à comparer au journal.")
        rows = journal.load(q.id)["trades"]
        rows = [t for t in rows if q.symbol in (None, t["symbol"])]
        if not rows:
            raise ValueError("Aucun trade de ce marché dans le journal.")
        if len({(t["symbol"], t["currency"]) for t in rows}) > 1:
            raise ValueError("Ce journal contient plusieurs marchés. Choisis celui de la stratégie.")
        live = corridor.table(rows, q.cash, q.factor)
        spec, money, start = q.spec, q.money.split(q.dataset), live["entry"].iloc[0]
        costs, account = money["costs"], money["account"]
    if q.dataset is None:
        raise ValueError("Choisis le marché du backtest.")
    cache = cache_for(q.dataset, spec)
    ts = cache.df["timestamp"]
    rows = _rows(run(spec, cache, costs, account))
    if not rows:
        raise ValueError("Le backtest ne donne aucun trade sur cette série.")
    back = corridor.table(rows)
    before = ts[ts < start]
    past = back[back["exit"] < start]
    if q.part == "unseen" and len(before):
        past = past[past["entry"] >= before.iloc[int(0.7 * len(before))]]
    elif len(before):
        notes.append("Si les réglages ont été choisis sur ces mêmes données, le backtest est flatté et le couloir est placé trop haut.")
    step = float(ts.diff().dt.total_seconds().median())
    theory = back[(back["entry"] >= start - pd.Timedelta(seconds=step))].reset_index(drop=True) if q.kind == "journal" else None
    if theory is not None and ts.iloc[-1] < live["entry"].iloc[-1]:
        notes.append("La série s'arrête avant la fin du journal. Les trades suivants n'ont pas de prix de comparaison.")
        theory = None if ts.iloc[-1] < start else theory
    out = corridor.study(past.reset_index(drop=True), back.iloc[:0] if live is None else live, now, theory, step, costs.fill() * 1e4)
    if track:
        low = out["bands"]["limit_low"]
        if track["open"]:
            k = min(track["counts"]["closed"], len(low) - 1)
            x = float(sum(t["x"] for t in track["positions"]))
            out["with_open"] = {"at": k + 1, "result": x, "below_limit": bool(x < low[k])}
            if x < low[k] and k + 1 >= corridor.FIRST and out["status"] != "out":
                out["say"] += " Avec la position ouverte, le résultat passe sous la limite basse. Ce n'est compté qu'à sa fermeture."
        out.update({k: track[k] for k in ("positions", "open", "counts", "result", "backtest", "health")})
    return Reply({**out, "notes": notes, "dataset": q.dataset, "data": library.describe(q.dataset)["label"]})
