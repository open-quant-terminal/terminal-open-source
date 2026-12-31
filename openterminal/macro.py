"""Macro context from official public sources. Nothing is redistributed: each terminal asks the source itself and keeps a local copy."""
from __future__ import annotations

import html
import json
import re
import threading
import time
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from .connectors import get_key, has_key
from .data import home, swap
from .macro_sources import AGENT, bls_calendar, census_calendar, econ_calendar, upcoming_auctions

NEW_YORK = ZoneInfo("America/New_York")
_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)  # one slow source must not hold the others


def _get(url: str, params: dict | None = None) -> bytes:
    r = httpx.get(url, params=params, timeout=25, follow_redirects=True, headers={"User-Agent": AGENT})
    if r.status_code >= 400:  # never repeat the address: it may contain the user's key
        raise ConnectionError(f"{httpx.URL(url).host} answered {r.status_code}")
    return r.content


def cached(name: str, hours: float, build):
    """Local copy. When the source is down, the last copy is returned and its age is shown."""
    f = home() / "macro" / f"{name}.json"
    f.parent.mkdir(exist_ok=True)
    with _locks[name]:
        old = json.loads(f.read_text()) if f.exists() else None
        if old and time.time() - old["at"] < hours * 3600:
            return old
        try:
            new = {"at": time.time(), "data": build()}
        except Exception as e:
            why = str(e) if isinstance(e, (ConnectionError, PermissionError)) else type(e).__name__
            return {**old, "error": why} if old else {"at": None, "data": None, "error": why}
        tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(new))
        swap(tmp, f)
        return new


# ---------------------------------------------------------------- calendar

HIGH = re.compile(r"FOMC|JOLTS|Job Openings|Employment Cost|ISM |Gross Domestic|^GDP|Personal Income|Consumer Price|Employment Situation|Producer Price|"
                  r"Monthly Sales for Retail|New Residential Construction|Durable Goods|Initial Claims", re.I)


def parse_ics(raw: str, source: str) -> list[dict]:
    text = re.sub(r"\r?\n[ \t]", "", raw)  # long lines are folded
    out = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", text, re.S):
        what, when = re.search(r"^SUMMARY[^:]*:(.*)$", block, re.M), re.search(r"^DTSTART[^:]*:(\d{8}T\d{6})Z", block, re.M)
        if what and when:
            title = what[1].strip().replace("\\,", ",").replace("\\;", ";")
            t = datetime.strptime(when[1], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            out.append({"time": t.isoformat(), "title": title, "source": source, "country": "US", "high": bool(HIGH.search(title))})
    return out


def parse_fed(raw: bytes) -> list[dict]:
    out = []
    for e in json.loads(raw.decode("utf-8-sig"))["events"]:
        days = re.findall(r"\d+", str(e.get("days", "")))
        month = str(e.get("month", ""))
        if not days or not re.fullmatch(r"\d{4}-\d{2}", month) or not e.get("title"):
            continue
        hour = re.match(r"(\d{1,2}):(\d{2})\s*([ap])", str(e.get("time", "")).lower())
        title, kind = html.unescape(re.sub(r"<[^>]+>", "", e["title"])).strip(), e.get("type", "")
        for d in days[-1:] if "FOMC" in kind.upper() + title.upper() else days:
            y, m = map(int, month.split("-"))
            try:
                t = datetime(y, m, int(d), int(hour[1]) % 12 + (12 if hour[3] == "p" else 0) if hour else 0, int(hour[2]) if hour else 0, tzinfo=NEW_YORK)
            except ValueError:
                continue
            out.append({"time": t.astimezone(UTC).isoformat(), "title": title, "source": "Federal Reserve", "country": "US", "all_day": not hour,
                        "kind": kind, "high": "FOMC" in kind.upper() + title.upper() })
    return out


def parse_fomc(raw: str) -> list[dict]:
    """Rate decisions already dated by the Fed for the coming year, absent from its general calendar. The statement comes out at 2 pm on the last day."""
    out = []
    parts = re.split(r">(\d{4}) FOMC Meetings<", raw)
    for year, block in zip(parts[1::2], parts[2::2], strict=True):
        row = r"fomc-meeting__month[^>]*><strong>([A-Za-z/]+)</strong></div>\s*<div class=\"[^\"]*fomc-meeting__date[^>]*>(\d+-\d+)\*?</div>"
        for month, days in re.findall(row, block):
            try:
                t = datetime.strptime(f"{year} {month.split('/')[-1][:3]} {days.split('-')[1]} 14", "%Y %b %d %H").replace(tzinfo=NEW_YORK)
            except ValueError:
                continue
            out.append({"time": t.astimezone(UTC).isoformat(), "title": "FOMC Meeting", "source": "Federal Reserve", "country": "US", "high": True})
    return out


def _fed() -> list[dict]:
    rows = parse_fed(_get("https://www.federalreserve.gov/json/calendar.json"))
    known = {e["time"][:10] for e in rows if e["title"].lower() == "fomc meeting"}
    more = parse_fomc(_get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm").decode("utf-8", "replace"))
    return rows + [e for e in more if e["time"][:10] not in known]


def _fred(start: date, end: date) -> list[dict]:
    """Release dates of every US agency, with the user's free key. FRED gives the day, not the hour."""
    rows, offset = [], 0
    while True:
        page = json.loads(_get("https://api.stlouisfed.org/fred/releases/dates", {
            "api_key": get_key("FRED_API_KEY"), "file_type": "json", "include_release_dates_with_no_data": "true", "sort_order": "asc",
            "realtime_start": start.isoformat(), "realtime_end": end.isoformat(), "limit": 1000, "offset": offset}))
        rows += page["release_dates"]
        offset += 1000
        if offset >= page["count"]:
            break
    return [{"time": f"{r['date']}T00:00:00+00:00", "title": r["release_name"], "source": "FRED", "country": "US", "all_day": True, "high": True}
            for r in rows if HIGH.search(r["release_name"])]


SHARED = ("international trade", "consumer price index", "producer price index", "employment situation", "job openings", "employment cost index", "productivity and costs", "import and export price")


def calendar(days_back: int = 7, days_ahead: int = 75) -> dict:
    now = datetime.now(UTC)
    start, end = now - timedelta(days=days_back), now + timedelta(days=days_ahead)
    parts = {
        "BEA": cached("bea", 12, lambda: parse_ics(_get("https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics").decode(), "BEA")),
        "Federal Reserve": cached("fed", 12, _fed),
        "New York Fed": cached("ny_calendar", 12, econ_calendar), "Census": cached("census_calendar", 12, census_calendar), "Treasury": cached("upcoming_auctions", 6, upcoming_auctions),
    }
    labour, until = bls_calendar()
    parts["BLS"] = {"data": labour, "at": None}
    if has_key("FRED_API_KEY"):
        parts["FRED"] = cached("fred", 12, lambda: _fred(now.date(), end.date()))
    rows = [{"high": bool(HIGH.search(e["title"])), **e} for p in parts.values() for e in p["data"] or [] if start <= datetime.fromisoformat(e["time"]) <= end]
    seen, once = set(), []
    for e in rows:  # the same release announced by two agencies
        t = re.sub(r"[^a-z ]", "", e["title"].lower())
        mark = (e["time"], next((k for k in SHARED if k in t), t))
        if e["source"] == "FRED" or mark not in seen:
            once.append(e)
        seen.add(mark)
    rows = once
    timed = {(e["time"][:10], m[0].lower()) for e in rows if e["source"] != "FRED" and (m := HIGH.search(e["title"]))}
    rows = [e for e in rows if e["source"] != "FRED" or (e["time"][:10], HIGH.search(e["title"])[0].lower()) not in timed]  # the agencies give the hour, FRED only the day
    return {"events": sorted(rows, key=lambda e: e["time"]), "sources": {k: {"at": v["at"], "error": v.get("error")} for k, v in parts.items()},
            "fred": has_key("FRED_API_KEY"), "complete": min(end.date().isoformat(), until),
            "say": None if until >= end.date().isoformat() else f"Emploi et inflation : dates connues jusqu'au {until[8:]}/{until[5:7]}/{until[:4]}. Mets le terminal à jour pour la suite."}


# ---------------------------------------------------------------- mood

def mood() -> dict:
    """Crypto Fear and Greed index, by alternative.me."""
    def build():
        rows = json.loads(_get("https://api.alternative.me/fng/", {"limit": 90}))["data"]
        return [{"time": int(r["timestamp"]), "value": int(r["value"])} for r in reversed(rows)]
    return cached("mood", 3, build)
