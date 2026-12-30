"""Free sources without a key: books and trades, perpetual contracts, options, on-chain figures, official news, insiders."""
from __future__ import annotations

from fastapi import APIRouter, Query

from .. import openfeeds
from ..api import Reply

router = APIRouter()


@router.get("/api/openfeeds")
def sources(check: bool = False):
    return Reply({"sources": openfeeds.check() if check else openfeeds.sources()})


@router.get("/api/openfeeds/book")
def book(venue: str = "binance", pair: str = "BTC/USDT", step: float | None = Query(None, gt=0), depth: int = Query(40, ge=5, le=200)):
    return Reply(openfeeds.book(venue, pair, step, depth))


@router.get("/api/openfeeds/flow")
def flow(venue: str = "binance", pair: str = "BTC/USDT", since: float = 0, trade: int = Query(0, ge=0)):
    return Reply(openfeeds.flow(venue, pair, since, trade))


@router.get("/api/openfeeds/derivatives")
def derivatives(coin: str = "BTC"):
    return Reply(openfeeds.derivatives(coin))


@router.get("/api/openfeeds/derivatives/history")
def derivatives_history(coin: str = "BTC", days: int = Query(20, ge=1, le=365)):
    return Reply(openfeeds.derivatives_history(coin, days))


@router.get("/api/openfeeds/options")
def options(coin: str = "BTC", expiry: str | None = None):
    return Reply(openfeeds.options(coin, expiry))


@router.get("/api/openfeeds/onchain")
def onchain(coin: str = "BTC", days: int = Query(365, ge=30, le=3650)):
    return Reply(openfeeds.onchain(coin, days))


@router.get("/api/openfeeds/news")
def news(only: str = "", limit: int = Query(60, ge=1, le=300)):
    return Reply(openfeeds.news(only, limit))


@router.get("/api/openfeeds/insiders")
def insiders(ticker: str = "AAPL", forms: int = Query(20, ge=1, le=60)):
    return Reply(openfeeds.insiders(ticker, forms))
