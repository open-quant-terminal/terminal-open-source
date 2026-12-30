"""Alerts: settings, rules, test and history. No route returns a secret."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .. import alerts
from ..api import Reply, flow_check, reads

router = APIRouter(prefix="/api/alerts")


class Settings(BaseModel):
    enabled: bool | None = None
    lang: str | None = None
    quiet: dict | None = None


class Channel(BaseModel):
    values: dict[str, str] = Field(max_length=2)


class Rule(BaseModel):
    rule: dict


class Switch(BaseModel):
    on: bool


class Try(BaseModel):
    channel: str


@router.get("")
def overview():
    return Reply(alerts.overview())


@router.post("/settings")
def settings(q: Settings):
    alerts.settings(q.enabled, q.lang, q.quiet)
    return Reply(alerts.overview())


@router.post("/channels/{name}")
def channel(name: str, q: Channel):
    """Empty values remove the channel."""
    alerts.set_channel(name, q.values)
    if not alerts.connected():
        alerts.settings(enabled=False)
    return Reply(alerts.overview())


@router.post("/rules")
def add(q: Rule):
    flow_check(*reads({"long": [c for c in q.rule.get("conds") or [] if isinstance(c, dict)]}))
    return Reply(alerts.add(q.rule))


@router.post("/rules/{rid}/remove")
def remove(rid: str):
    alerts.change(rid, remove=True)
    return Reply(alerts.overview())


@router.post("/rules/{rid}/switch")
def switch(rid: str, q: Switch):
    alerts.change(rid, on=q.on)
    return Reply(alerts.overview())


@router.post("/test")
def test(q: Try):
    return Reply(alerts.test(q.channel))


@router.get("/history")
def history():
    return Reply(alerts.history())
