"""Seasonality of one stored series."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .. import seasonality
from ..api import Money, Reply, cache_for

router = APIRouter()


class Season(BaseModel):
    dataset: str
    clock: str = "UTC"
    money: Money = Money()
    unseen: float = Field(0.3, ge=0.1, le=0.6)
    reveal: bool = False


@router.post("/api/seasonality")
def study(q: Season):
    return Reply(seasonality.study(cache_for(q.dataset).df, q.clock, q.money.split(q.dataset)["costs"], share=1 - q.unseen, reveal=q.reveal))
