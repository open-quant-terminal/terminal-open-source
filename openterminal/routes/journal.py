"""Trade journal: upload, choices, save, analysis. The file itself is never kept."""
from __future__ import annotations

from fastapi import APIRouter, UploadFile
from pydantic import BaseModel, Field

from .. import journal
from ..api import Reply, Rules, cache_for

router = APIRouter(prefix="/api/journal")


class Choices(BaseModel):
    options: dict = {}


class Keep(Choices):
    name: str = Field("", max_length=120)
    into: str | None = None


class Study(BaseModel):
    clock: str = "UTC"
    cash: float = Field(10_000, gt=0)
    currency: str | None = None
    symbol: str | None = None
    side: int | None = Field(None, ge=-1, le=1)
    start: str | None = None
    end: str | None = None
    dataset: str | None = None
    rules: Rules | None = None


@router.get("")
def journals():
    return Reply(journal.journals())


@router.post("/upload")
def upload(file: UploadFile):
    return Reply(journal.upload(file.file.read(journal.MAX_BYTES + 1), file.filename or ""))


@router.post("/draft/{did}")
def draft(did: str, q: Choices):
    """The same file under other choices: columns, day or month first, time zone, one trade per position or per lot."""
    return Reply(journal.read(did, q.options))


@router.post("/draft/{did}/save")
def save(did: str, q: Keep):
    return Reply(journal.save(did, q.options, q.name, q.into))


@router.get("/{jid}")
def one(jid: str):
    return Reply(journal.load(jid))


@router.post("/{jid}/remove")
def remove(jid: str):
    journal.remove(jid)
    return Reply(journal.journals())


@router.post("/{jid}/analysis")
def analysis(jid: str, q: Study):
    bars = cache_for(q.dataset).df if q.dataset else None
    return Reply(journal.analyse(journal.load(jid)["trades"], q.clock, q.cash, q.currency, q.symbol, q.side or None, q.start, q.end, bars, q.rules.rules() if q.rules else None))
