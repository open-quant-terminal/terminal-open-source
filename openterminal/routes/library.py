"""Free markets to install in one click, what each stored series is, the clock they share, and the perpetuals of Hyperliquid."""
from __future__ import annotations

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from .. import api, connectors, library, openfeeds
from ..api import Reply, submit

router = APIRouter()


@router.get("/api/library/markets")
def markets():
    return Reply(library.catalogue())


class Pack(BaseModel):
    ids: list[str] = Field([], max_length=60)


@router.post("/api/jobs/library")
def job_library(q: Pack):
    """Without ids, the small pack suggested at the start."""
    ids = q.ids or [i for i, e in library.ENTRIES.items() if e.start]
    for i in ids:
        library.split_id(i)
    return submit("library", 100, lambda tell: library.pack(ids, tell))


@router.post("/api/jobs/gather")
def job_gather():
    """Every free market not stored yet, one source beside the other."""
    return api.gather_free()


@router.get("/api/library/gather")
def gathering():
    """The download in progress, if any, for a screen that was just opened."""
    job = next((j["id"] for j in api._jobs.values() if j["kind"] == "gather" and j["state"] in ("waiting", "running")), None)
    return {"job": job, "state": library.gathering(), "missing": len(library.everything())}


@router.post("/api/library/gather/stop")
def stop_waiting():
    """Between two parts of the download nothing runs: this keeps the next one from starting."""
    if library.gathering() == "on":
        library.gathering("stopped")
    return gathering()


@router.get("/api/library/align")
def align(a: str, b: str):
    return Reply(library.align(a, b))


@router.get("/api/library/check")
def check(datasets: str = Query(max_length=2000), account: str | None = None, instrument: str | None = None, search: bool = False):
    """Before a search: do these prices suit this account? Never fails for a bad match, it says it. With `search`, they must also go back far enough."""
    names = [n for n in datasets.split(",") if n]
    kind = "futures" if instrument == "future" else library.account_kind(account)
    found = library.judge(names, kind)
    if search and found["level"] != "refuse" and (short := library.too_short(names)):
        found |= {"level": "refuse", "say": short}
    return Reply({"account_kind": kind, **found, "data": [{**library.describe(n), "clock": library.clock(n)} for n in names]})


class About(BaseModel):
    name: str
    instrument: str | None = None
    zone: str | None = Field(None, max_length=60)


@router.post("/api/library/about")
def about(q: About):
    """For an imported file: what it is, and the clock it was written with."""
    return library.declare(q.name, q.instrument, q.zone)


# ---------------------------------------------------------------- Hyperliquid

@router.get("/api/hyperliquid")
def perps(kind: str = "", q: str = "", limit: int = Query(100, ge=1, le=1000)):
    r = openfeeds.hyper_perps()
    want = q.strip().upper()
    rows = [p for p in r["perps"] if kind in ("", p["kind"]) and want in p["coin"].upper()]
    return Reply({**r, "total": len(rows), "kinds": connectors.HYPER_KINDS, "perps": rows[:limit]})


@router.get("/api/hyperliquid/book")
def book(coin: str = "BTC", wide: bool = False):
    return Reply(openfeeds.hyper_book(coin, wide))


@router.get("/api/hyperliquid/funding")
def funding(coin: str = "BTC", days: int = Query(7, ge=1, le=90)):
    return Reply(openfeeds.hyper_funding(coin, days))
