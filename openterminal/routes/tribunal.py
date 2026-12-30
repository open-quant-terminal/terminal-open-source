"""The tribunal of a strategy, as a background job."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from .. import tribunal
from ..api import Reply, Test, cache_for, submit

router = APIRouter()


class Trial(Test):
    unseen: float = Field(0.3, ge=0, le=0.6)
    reveal: bool = False
    tries: int = Field(1, ge=1, le=1_000_000)
    mode: Literal["quick", "full"] = "quick"
    seed: int = Field(0, ge=0)


@router.get("/api/tribunal")
def about():
    """The trials in their order and the rules of the verdict, to draw the room before the start."""
    return Reply({"trials": [{"id": k, "name": tribunal.TITLES[k][0], "question": tribunal.TITLES[k][1], "key": k in tribunal.KEY} for k, _ in tribunal.ORDER],
                  "rules": tribunal.RULES, "caution": tribunal.CAUTION})


@router.post("/api/jobs/tribunal")
def job_tribunal(q: Trial):
    cache = cache_for(q.dataset, q.spec)
    tribunal.validate(q.spec)
    return submit("tribunal", 100, lambda tell: tribunal.judge(q.spec, cache, unseen=q.unseen, reveal=q.reveal, tries=q.tries, mode=q.mode, seed=q.seed, tell=tell, **q.money.split(q.dataset)))
