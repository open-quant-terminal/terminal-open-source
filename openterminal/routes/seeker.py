"""Search by goal, as a background job. It stops with /api/jobs/{id}/cancel."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .. import library, seeker
from ..api import Money, Reply, cache_for, drawable, submit

router = APIRouter()


class Goal(BaseModel):
    goal: Literal["challenge", "funded", "capital"]
    datasets: list[str] = Field(min_length=1, max_length=6)
    account: str | None = None
    minutes: float = Field(2, ge=0.2, le=60)
    max_loss: float = Field(0.01, gt=0, le=0.1)
    finalists: int = Field(3, ge=1, le=5)
    attempts: int = Field(seeker.MOST_TRIES, ge=20, le=seeker.MOST_TRIES)
    seed: int = Field(0, ge=0, le=1_000_000)
    money: Money = Money()
    instrument: Literal["future"] | None = None


@router.get("/api/seeker")
def about():
    return Reply({"goals": seeker.GOALS, "stages": seeker.STAGES, "families": list(seeker.FAMILIES.values()), "sealed_share": 1 - seeker.SHARE})


@router.post("/api/jobs/seeker")
def job_seeker(q: Goal):
    seeker.rules_for(q.goal, q.account)
    prices = library.used(list(dict.fromkeys(q.datasets)), q.account if q.goal != "capital" else None, None, q.instrument)
    if q.goal != "capital" and (short := library.too_short(list(dict.fromkeys(q.datasets)))):
        raise ValueError(short)
    frames = {n: cache_for(n).df for n in dict.fromkeys(q.datasets)}
    for n, df in frames.items():
        seeker.market(n, df, q.goal)  # says now what is missing, not at the end of a queue
    costs, account = {n: q.money.split(n)["costs"] for n in frames}, q.money.split()["account"]
    return submit("seeker", 100, lambda tell: {
        **seeker.search(q.goal, frames, q.account, q.minutes, q.max_loss, costs, account, q.seed, q.attempts, q.finalists, drawable, True, tell), **prices})
