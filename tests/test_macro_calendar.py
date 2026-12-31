"""The dates of the main American releases, from the schedule shipped with the terminal and the calendars read online. No network."""
import re
from datetime import UTC, datetime

import pytest

from openterminal import macro, macro_sources


def test_the_schedule_is_whole():
    rows, until = macro_sources.bls_calendar()
    count = {t: sum(e["title"] == t for e in rows) for t in {e["title"] for e in rows}}
    assert all(count[t] == 12 for t in ("Consumer Price Index", "Employment Situation", "Producer Price Index", "Job Openings and Labor Turnover Survey"))
    at = {(e["title"], e["time"]) for e in rows}
    assert ("Employment Situation", "2027-01-08T13:30:00+00:00") in at and ("Consumer Price Index", "2027-07-14T12:30:00+00:00") in at  # winter, summer
    assert all(datetime.fromisoformat(e["time"]).weekday() < 5 and e["time"][:10] <= until for e in rows)


@pytest.fixture
def now(monkeypatch):
    def freeze(day, extra=()):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromisoformat(day + "T12:00:00+00:00").astimezone(tz or UTC)
        monkeypatch.setattr(macro, "datetime", Clock)
        monkeypatch.setattr(macro, "has_key", lambda k: False)
        monkeypatch.setattr(macro, "cached", lambda name, *_: {"at": 0, "data": [e for e in extra if e["source"] == {"census_calendar": "Census", "bea": "BEA"}.get(name)]})
        return macro.calendar()
    return freeze


def test_next_month_is_never_empty(now):
    c = now("2026-12-31")
    high = [e["title"] for e in c["events"] if e["high"]]
    assert {"Employment Situation", "Consumer Price Index", "Producer Price Index", "Job Openings and Labor Turnover Survey"} <= set(high) and c["say"] is None


def test_the_end_of_the_schedule_is_said(now):
    assert re.search("31/12/2027", now("2027-12-01")["say"])


def test_a_release_told_twice_is_shown_once(now):
    e = {"time": "2027-01-07T13:30:00+00:00", "country": "US"}
    c = now("2026-12-31", [{**e, "title": "U.S. International Trade in Goods and Services, November 2026", "source": "BEA"}, {**e, "title": "U.S. International Trade", "source": "Census"}])
    assert sum("International Trade" in x["title"] for x in c["events"]) == 1
