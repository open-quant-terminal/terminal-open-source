"""Levels read on the option chains."""
from __future__ import annotations

from fastapi import APIRouter, Query

from .. import gex
from ..api import Reply

router = APIRouter()


@router.get("/api/gex")
def levels(symbol: str = Query(max_length=120), bucket: str = "month"):
    return Reply(gex.levels(symbol, bucket))


@router.get("/api/gex/markets")
def markets():
    return Reply(gex.markets())
