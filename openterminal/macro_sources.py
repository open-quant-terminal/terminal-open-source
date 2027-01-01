"""Readers for the official pages behind the macro screen. None needs a key. Every reader returns plain lists of dates and values, exactly as published."""
from __future__ import annotations

import csv
import html
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from .data import home

NEW_YORK = ZoneInfo("America/New_York")
AGENT = "terminal-open-source/1.0"
MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
Line = dict[str, list]  # {"t": [dates], "v": [values]}


def fetch(url: str, params: dict | None = None, method: str = "GET", timeout: float = 40, **more) -> httpx.Response:
    r = httpx.request(method, url, params=params, timeout=timeout, follow_redirects=True, headers={"User-Agent": AGENT}, **more)
    if r.status_code >= 400:  # never repeat the address: it may contain the user's key
        raise ConnectionError(f"{httpx.URL(url).host} answered {r.status_code}")
    return r


def line(rows) -> Line:
    """Sorted, one value a date: a later row corrects an earlier one."""
    kept = dict(sorted(rows))
    return {"t": list(kept), "v": list(kept.values())}


def number(s) -> float | None:
    try:
        v = float(str(s).replace(",", "").strip())
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def table(raw: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(raw.lstrip("\ufeff"))))


def us_date(s: str) -> str:
    return datetime.strptime(s.strip(), "%m/%d/%Y").date().isoformat()


# ---------------------------------------------------------------- Treasury

FIRST_YEAR = 2007
KINDS = {"nominal": "daily_treasury_yield_curve", "real": "daily_treasury_real_yield_curve"}


def parse_curve(raw: str) -> dict:
    """Daily par yields. The list of maturities changes with the years, so each row is read by its column names."""
    rows = {}
    for r in table(raw):
        day = us_date(r.pop("Date"))
        rows[day] = {years(k): v for k, s in r.items() if k and (v := number(s)) is not None}
    return rows


def years(name: str) -> float:
    n, unit = name.strip().split()[:2]
    return round(float(n) / 12, 6) if unit.lower().startswith("mo") else float(n)


def curve(kind: str, cached) -> dict:
    """Every year since 2007. Past years never change and stay on disk."""
    today = datetime.now(NEW_YORK)
    now = today.year

    def one(year: int):
        def build():
            url = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
            try:
                raw = fetch(url, {"type": KINDS[kind], "field_tdr_date_value": year, "page": "", "_format": "csv"}).text
            except ConnectionError as e:
                if year == now and today.month == 1 and today.day < 8 and str(e).endswith("answered 404"):
                    return {}  # the file of a new year appears with its first trading day
                raise
            return {d: list(v.items()) for d, v in parse_curve(raw).items()} if raw.startswith("Date") else {}
        return cached(f"ust_{kind}_{year}" + ("" if year == now else "_full"), 2 if year == now else 24 * 60, build)

    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(one, range(FIRST_YEAR, now + 1)))
    days = {d: {float(k): v for k, v in row} for p in parts for d, row in (p["data"] or {}).items()}
    broken = next((p["error"] for p in parts if p.get("error")), None)
    return {"at": parts[-1]["at"], "data": dict(sorted(days.items())) or None, "error": broken}


def auctions() -> list[dict]:
    """Results of Treasury note and bond sales, as published by TreasuryDirect."""
    out = []
    for kind in ("Note", "Bond", "TIPS"):
        for r in fetch("https://www.treasurydirect.gov/TA_WS/securities/auctioned", {"format": "json", "days": 400, "type": kind}).json():
            out.append(parse_auction(r, kind))
    return sorted((a for a in out if a), key=lambda a: a["date"], reverse=True)


def parse_auction(r: dict, kind: str) -> dict | None:
    cover, rate = number(r.get("bidToCoverRatio")), number(r.get("highYield"))
    sold = [number(r.get(f"{k}CompetitiveParAwarded")) or 0 for k in ("indirectBidders", "directBidders", "primaryDealers")]
    if cover is None or rate is None or not sum(sold):
        return None
    return {"date": r["competitiveAuctionCloseDate"][:10], "kind": kind, "term": r["originalSecurityTerm"], "rate": rate, "cover": cover,
            "size": (number(r.get("offeringAmount")) or 0) / 1e9, "indirect": sold[0] / sum(sold), "direct": sold[1] / sum(sold), "dealers": sold[2] / sum(sold)}


def upcoming_auctions() -> list[dict]:
    out = []
    for r in fetch("https://www.treasurydirect.gov/TA_WS/securities/upcoming", {"format": "json"}).json():
        day, hour = r["competitiveAuctionCloseDate"][:10], r.get("competitiveAuctionCloseTime") or ""
        t = datetime.strptime(f"{day} {hour}", "%Y-%m-%d %I:%M %p") if hour else datetime.strptime(day, "%Y-%m-%d")
        size = number(r.get("offeringAmount"))
        out.append({"time": t.replace(tzinfo=NEW_YORK).astimezone(UTC).isoformat(), "source": "Treasury", "country": "US", "high": r["type"] in ("Note", "Bond"), "all_day": not hour,
                    "title": f"{r['securityTerm']} {r['type']} Auction" + (f", ${size / 1e9:.0f}B" if size else "")})
    return out


def treasury_cash(since: str = "2021-10-01") -> Line:
    """Closing balance of the Treasury's account at the Fed, in billions, from the Daily Treasury Statement."""
    rows = fetch("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance", {
        "filter": f"record_date:gte:{since}", "fields": "record_date,account_type,open_today_bal", "sort": "record_date", "page[size]": 10000}).json()["data"]
    return line((r["record_date"], v / 1000) for r in rows if "Closing Balance" in r["account_type"] and (v := number(r["open_today_bal"])) is not None)


# ---------------------------------------------------------------- Federal Reserve

def parse_frb(raw: str, names: dict[str, str], since: str) -> dict[str, Line]:
    """Series of a Federal Reserve data file. Missing days carry a status other than A."""
    out = {}
    for key, name in names.items():
        at = raw.find(f'SERIES_NAME="{name}"')
        if at < 0:
            raise ValueError(f"series {name} is gone from the file")
        block = raw[at:raw.index("</kf:Series>", at)]
        out[key] = line((t, float(v)) for s, v, t in re.findall(r'OBS_STATUS="(\w+)" OBS_VALUE="([^"]+)" TIME_PERIOD="([^"]+)"', block) if s == "A" and t >= since)
    return out


def frb(release: str, names: dict[str, str], since: str = "2007-01-01") -> dict:
    pack = zipfile.ZipFile(io.BytesIO(fetch("https://www.federalreserve.gov/datadownload/Output.aspx", {"rel": release, "filetype": "zip"}).content))
    info = pack.getinfo(f"{release}_data.xml")  # its date is the one of the file, not of the release: it is not shown
    return {"published": None, "series": parse_frb(pack.read(info).decode(), names, since)}


BALANCE = {"assets": "RESPPA_N.WW", "treasuries": "RESPPALGUO_N.WW", "mortgages": "RESPPALGASMO_N.WW", "loans": "RESPPALD_N.WW", "repos": "RESPPALGTR_N.WW",
           "reserves": "RESH4R_N.WW", "cash": "RESPPLLDT_N.WW", "reverse": "RESPPLLRD_N.WW", "foreign": "RESPPLLRF_N.WW", "currency": "RESTBC_N.WW"}
INDUSTRY = {"output": "IP.B50001.S", "factories": "IP.B00004.S", "capacity": "CAPUTL.B50001.S"}
LENDING = {"large": "SUBLPDCILS_N.Q", "small": "SUBLPDCISS_N.Q", "cards": "SUBLPDCLCS_N.Q", "building": "SUBLPDRCSN_N.Q"}


def excess_bond_premium() -> dict[str, Line]:
    """Corporate spread, excess bond premium and probability of recession, from Federal Reserve staff (Gilchrist and Zakrajsek, updated by Favara and others)."""
    rows = table(fetch("https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv").text)
    return {k: line((r["date"], v) for r in rows if (v := number(r[c])) is not None) for k, c in (("spread", "gz_spread"), ("premium", "ebp"), ("recession", "est_prob"))}


def overnight(since: str = "2018-01-01") -> dict:
    """Overnight rates and the Fed's range, from the New York Fed."""
    ends = {"startDate": since, "endDate": datetime.now(NEW_YORK).date().isoformat(), "type": "rate"}
    base = "https://markets.newyorkfed.org/api"
    funds = fetch(f"{base}/rates/unsecured/effr/search.json", ends).json()["refRates"]
    repo = fetch(f"{base}/rates/secured/sofr/search.json", ends).json()["refRates"]
    return {"funds": line((r["effectiveDate"], r["percentRate"]) for r in funds if r.get("percentRate") is not None),
            "low": line((r["effectiveDate"], r["targetRateFrom"]) for r in funds if r.get("targetRateFrom") is not None),
            "high": line((r["effectiveDate"], r["targetRateTo"]) for r in funds if r.get("targetRateTo") is not None),
            "secured": line((r["effectiveDate"], r["percentRate"]) for r in repo if r.get("percentRate") is not None),
            "tail": line((r["effectiveDate"], r["percentPercentile99"]) for r in repo if r.get("percentPercentile99") is not None)}


def reverse_repo(since: str = "2018-01-01") -> Line:
    """Money parked at the Fed each evening, in billions. Small tests held the same day are left out."""
    rows = fetch("https://markets.newyorkfed.org/api/rp/reverserepo/propositions/search.json", {"startDate": since}).json()["repo"]["operations"]
    best: dict[str, float] = {}
    for r in rows:
        best[r["operationDate"]] = max(best.get(r["operationDate"], 0), r["totalAmtAccepted"] / 1e9)
    return line(best.items())


def parse_econ_calendar(raw: str, year: int, month: int) -> list[dict]:
    """Month grid of the New York Fed. Releases of the BEA, of the Census and of the Board come from their own calendars."""
    out = []
    for cell in re.findall(r'<td[^>]*class="somatd[^>]*>\s*<div>(.*?)</div>', raw, re.S):
        day = re.match(r"\s*(\d{1,2})\b", cell)
        if not day:
            continue
        for link, name, h, m in re.findall(r'<a href="([^"]*)"[^>]*>([^<]+)</a>\s*<br\s*/?>\s*\((\d{1,2}):(\d{2})\)', cell):
            if any(x in link for x in ("bea.gov", "federalreserve.gov", "census.gov")):
                continue
            hour = int(h) + (12 if int(h) < 7 else 0)  # the page writes 02:00 for two in the afternoon
            t = datetime(year, month, int(day[1]), hour, int(m), tzinfo=NEW_YORK)
            out.append({"time": t.astimezone(UTC).isoformat(), "title": html.unescape(name).strip(), "source": "New York Fed", "country": "US"})
    return out


def parse_census(raw: str) -> list[dict]:
    """Release calendar of the Census Bureau, a year ahead: retail sales, housing, orders, trade."""
    out = []
    for name, at, month in re.findall(r'<a href="[^"]*">([^<]+)</a></td>\s*<td sorttable_customkey="(\d{12})">[^<]*</td>\s*<td>[^<]*</td>\s*<td>([^<]*)</td>', raw):
        name = re.sub(r"\s*\([^)]*\)|--.*", "", " ".join(name.split()))  # the long names repeat what the report holds
        t = datetime.strptime(at, "%Y%m%d%H%M").replace(tzinfo=NEW_YORK)
        out.append({"time": t.astimezone(UTC).isoformat(), "title": f"{html.unescape(name).strip()}, {month.strip()}".rstrip(", "), "source": "Census", "country": "US"})
    return out


def census_calendar() -> list[dict]:
    out = parse_census(fetch("https://www.census.gov/economic-indicators/calendar-listview.html").text)
    if not out:
        raise ConnectionError("census.gov has no calendar any more")
    return out


def bls_calendar() -> tuple[list[dict], str]:
    """Jobs, inflation and producer prices for the whole year, copied from the schedule of the Bureau of Labor Statistics: its site turns programs away. And the last day it covers."""
    book = json.loads((Path(__file__).parent / "bls_calendar.json").read_text("utf-8"))
    rows = [{"time": datetime.fromisoformat(f"{d}T{r['at']}").replace(tzinfo=NEW_YORK).astimezone(UTC).isoformat(), "title": r["title"], "source": "BLS", "country": "US"}
            for r in book["releases"] for d in r["days"]]
    return rows, book["until"]


def econ_calendar() -> list[dict]:
    today = datetime.now(NEW_YORK).date()
    after = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
    out = []
    for d in (today, after):
        page = f"i-{list(MONTHS)[d.month - 1]}{d:%y}.html" if d is after else "nationalecon_cal.html"
        raw = fetch(f"https://www.newyorkfed.org/research/calendars/{page}").text
        if f"{d:%B %Y}" in raw:
            out += parse_econ_calendar(raw, d.year, d.month)
    if not out:
        raise ConnectionError("newyorkfed.org has no calendar for this month")
    return out


# ---------------------------------------------------------------- labour and prices (BLS), claims (Department of Labor)

LABOUR = {
    "cpi": "CUSR0000SA0", "core": "CUSR0000SA0L1E", "goods": "CUSR0000SACL1E", "services": "CUSR0000SASLE", "shelter": "CUSR0000SAH1", "other_services": "CUSR0000SASL2RS",
    "energy": "CUSR0000SA0E", "food": "CUSR0000SAF1", "cpi_raw": "CUUR0000SA0", "core_raw": "CUUR0000SA0L1E", "goods_raw": "CUUR0000SACL1E", "services_raw": "CUUR0000SASLE",
    "shelter_raw": "CUUR0000SAH1", "other_services_raw": "CUUR0000SASL2RS", "energy_raw": "CUUR0000SA0E", "food_raw": "CUUR0000SAF1", "ppi": "WPSFD4", "ppi_core": "WPSFD49116",
    "unemployment": "LNS14000000", "underused": "LNS13327709", "participation": "LNS11300000", "prime": "LNS12300060", "jobless": "LNS13000000",
    "payrolls": "CES0000000001", "private": "CES0500000001", "wage": "CES0500000003", "hours": "CES0500000002",
    "openings": "JTS000000000000000JOL", "quits": "JTS000000000000000QUR", "hires": "JTS000000000000000HIL"}


def parse_bls(reply: dict) -> dict[str, Line]:
    if reply.get("status") != "REQUEST_SUCCEEDED":
        raise ConnectionError("bls.gov refused the request: " + "; ".join(reply.get("message") or [])[:120])
    names = {v: k for k, v in LABOUR.items()}
    return {names[s["seriesID"]]: line((f"{r['year']}-{r['period'][1:]}-01", v) for r in s["data"] if r["period"] != "M13" and (v := number(r["value"])) is not None)
            for s in reply["Results"]["series"] if s["data"]}


def labour() -> dict[str, Line]:
    """Two requests for every series: without a key, the BLS allows 25 series a request and 25 requests a day."""
    now = datetime.now(NEW_YORK).year
    ids, out = list(LABOUR.values()), {}
    for part in (ids[:25], ids[25:]):
        out |= parse_bls(fetch("https://api.bls.gov/publicAPI/v2/timeseries/data/", method="POST", json={"seriesid": part, "startyear": str(now - 9), "endyear": str(now)}).json())
    return out


def parse_claims(raw: str) -> dict[str, Line]:
    first, average, going = [], [], []
    for w in re.findall(r"<week>(.*?)</week>", raw, re.S):
        day = us_date(re.search(r"<weekEnded>([^<]+)", w)[1])
        for name, tag, out in (("InitialClaims", "SA", first), ("InitialClaims", "SA4WK", average), ("ContinuedClaims", "SA", going)):
            box = re.search(rf"<{name}>(.*?)</{name}>", w, re.S)
            v = box and re.search(rf"<{tag}>([^<]+)</{tag}>", box[1])
            if v and (n := number(v[1])):
                out.append((day, n / 1000))
    return {"first": line(first), "average": line(average), "going": line(going)}


def claims() -> dict[str, Line]:
    now = datetime.now(NEW_YORK).year
    return parse_claims(fetch("https://oui.doleta.gov/unemploy/wkclaims/report.asp", method="POST",
                              data={"level": "us", "strtdate": str(now - 9), "enddate": str(now), "filetype": "xml", "submit": "Submit"}).text)


# ---------------------------------------------------------------- national accounts (BEA), retail sales (Census), activity (Chicago Fed)

GROWTH = {"gdp": "A191RL", "consumption": "DPCERY", "fixed": "A007RY", "stocks": "A014RY", "trade": "A019RY", "government": "A822RY", "private": "PB000003"}
SPENDING = {"pce": "DPCERG", "core": "DPCCRG", "supercore": "IA001260", "real": "DPCERX", "income": "A067RX", "saving": "A072RC"}


def parse_bea(rows, names: dict[str, str]) -> dict[str, Line]:
    """Flat file: code, period, "value". Quarters are dated by their first month."""
    found: dict[str, list] = {k: [] for k in names}
    codes = {v: k for k, v in names.items()}
    for row in rows:
        code, _, rest = row.partition(",")
        if code in codes:
            when, _, value = rest.partition(",")
            v = number(value.strip().strip('"'))
            month = 3 * int(when[5:]) - 2 if when[4] == "Q" else int(when[5:])
            if v is not None:
                found[codes[code]].append((f"{when[:4]}-{month:02d}-01", v))
    return {k: line(v) for k, v in found.items()}


def bea(every: str, names: dict[str, str]) -> dict:
    """The whole file is large: it is only read again when the BEA has replaced it."""
    url = f"https://apps.bea.gov/national/Release/TXT/NipaData{every}.txt"
    stamp = fetch(url, method="HEAD").headers.get("last-modified", "")
    kept = home() / "macro" / f"bea_{every.lower()}.json"
    old = json.loads(kept.read_text())["data"] if kept.exists() else None
    if old and stamp and old["stamp"] == stamp and set(old["series"]) == set(names):
        return old
    with httpx.stream("GET", url, timeout=60, follow_redirects=True, headers={"User-Agent": AGENT}) as r:
        if r.status_code >= 400:
            raise ConnectionError(f"apps.bea.gov answered {r.status_code}")
        series = parse_bea(r.iter_lines(), names)
    return {"stamp": stamp, "published": parsedate_to_datetime(stamp).astimezone(NEW_YORK).date().isoformat() if stamp else None, "series": series}


RETAIL = {"total": "44X72", "control": "44W72"}


def parse_marts(raw: str) -> dict:
    """Advance retail sales, seasonally adjusted, in millions of dollars."""
    parts = {}
    for name, body in re.findall(r"^(CATEGORIES|DATA TYPES|TIME PERIODS|DATA)\r?\n(.*?)(?=\r?\n\r?\n|\Z)", raw, re.S | re.M):
        parts[name] = table(body)
    cats, kinds = {r["cat_idx"]: r["cat_code"] for r in parts["CATEGORIES"]}, {r["dt_idx"]: r["dt_code"] for r in parts["DATA TYPES"]}
    when = {r["per_idx"]: f"{r['per_name'][4:]}-{MONTHS[r['per_name'][:3].lower()]:02d}-01" for r in parts["TIME PERIODS"]}
    rows: dict[str, list] = {k: [] for k in RETAIL}
    code = {v: k for k, v in RETAIL.items()}
    for r in parts["DATA"]:
        k = code.get(cats.get(r["cat_idx"], ""))
        if k and kinds.get(r["dt_idx"]) == "SM" and r["is_adj"] == "1" and (v := number(r["val"])) is not None:
            rows[k].append((when[r["per_idx"]], v))
    said = re.search(r"DATA UPDATED ON\s+\w+, (\d{1,2})-(\w{3})-(\d{2})", raw)
    return {"published": f"20{said[3]}-{MONTHS[said[2].lower()]:02d}-{int(said[1]):02d}" if said else None, "series": {k: line(v) for k, v in rows.items()}}


def retail() -> dict:
    pack = zipfile.ZipFile(io.BytesIO(fetch("https://www.census.gov/econ_getzippedfile/", {"programCode": "MARTS"}).content))
    return parse_marts(pack.read("MARTS-mf.csv").decode("utf-8", "replace"))


def chicago() -> dict[str, Line]:
    """National activity index: 85 monthly series in one, 0 is trend growth."""
    rows = table(fetch("https://api.data.chicagofed.org/CFNAI/cfnai-data-series-csv.csv").text)
    return {k: line((r["Date"].replace("/", "-") + "-01", v) for r in rows if (v := number(r[c])) is not None)
            for k, c in (("index", "CFNAI"), ("average", "CFNAI_MA3"), ("production", "P_I"), ("jobs", "EU_H"), ("households", "C_H"), ("orders", "SO_I"))}


def conditions() -> dict[str, Line]:
    """Chicago Fed financial conditions, weekly, 0 is the average since 1971."""
    rows = table(fetch("https://api.data.chicagofed.org/NFCI/nfci-data-series-csv.csv").text)
    return {k: line((us_date(r["Friday_of_Week"]), v) for r in rows if (v := number(r[c])) is not None)
            for k, c in (("index", "NFCI"), ("adjusted", "ANFCI"), ("risk", "Risk"), ("credit", "Credit"), ("leverage", "Leverage"))}


STRESS = {"index": "OFR FSI", "credit": "Credit", "equity": "Equity valuation", "safe": "Safe assets", "funding": "Funding", "volatility": "Volatility"}


def stress() -> dict[str, Line]:
    """Financial stress index of the Office of Financial Research, daily, 0 is normal."""
    rows = table(fetch("https://www.financialresearch.gov/financial-stress-index/data/fsi.csv").text)
    return {k: line((r["Date"], v) for r in rows if (v := number(r[c])) is not None) for k, c in STRESS.items()}


# ---------------------------------------------------------------- positions (CFTC)

FUTURES = [
    ("13874A", "S&P 500 E-mini", "equity"), ("209742", "Nasdaq 100", "equity"), ("239742", "Russell 2000", "equity"), ("124603", "Dow Jones", "equity"), ("1170E1", "VIX", "equity"),
    ("042601", "US 2Y", "rates"), ("044601", "US 5Y", "rates"), ("043602", "US 10Y", "rates"), ("020601", "US 30Y", "rates"), ("134741", "SOFR 3M", "rates"), ("045601", "Fed Funds", "rates"),
    ("099741", "Euro", "currency"), ("097741", "Yen", "currency"), ("096742", "British pound", "currency"), ("092741", "Swiss franc", "currency"), ("090741", "Canadian dollar", "currency"),
    ("232741", "Australian dollar", "currency"), ("112741", "NZ dollar", "currency"), ("095741", "Mexican peso", "currency"),
    ("067651", "Crude oil WTI", "energy"), ("023651", "Natural gas", "energy"), ("111659", "Gasoline", "energy"), ("022651", "Heating oil", "energy"),
    ("088691", "Gold", "metal"), ("084691", "Silver", "metal"), ("085692", "Copper", "metal"), ("076651", "Platinum", "metal"),
    ("002602", "Corn", "farm"), ("001602", "Wheat", "farm"), ("005602", "Soybeans", "farm"), ("080732", "Sugar", "farm"), ("083731", "Coffee", "farm"),
    ("073732", "Cocoa", "farm"), ("033661", "Cotton", "farm"),
    ("133741", "Bitcoin", "crypto"), ("146021", "Ether", "crypto")]
FINANCIAL = {"dealers": ("dealer_positions_long_all", "dealer_positions_short_all"), "managers": ("asset_mgr_positions_long", "asset_mgr_positions_short"),
             "hedge": ("lev_money_positions_long", "lev_money_positions_short")}
PHYSICAL = {"producers": ("prod_merc_positions_long", "prod_merc_positions_short"), "swaps": ("swap_positions_long_all", "swap__positions_short_all"),
            "funds": ("m_money_positions_long_all", "m_money_positions_short_all")}


def cftc(dataset: str, fields: list[str], since: date) -> list[dict]:
    codes = ",".join(f"'{c}'" for c, _, _ in FUTURES)
    return fetch(f"https://publicreporting.cftc.gov/resource/{dataset}.json", {
        "$select": ",".join(["cftc_contract_market_code", "report_date_as_yyyy_mm_dd", "open_interest_all", *fields]),
        "$where": f"cftc_contract_market_code in({codes}) and report_date_as_yyyy_mm_dd>'{since}'", "$limit": 50000}).json()


def positions() -> dict:
    """Futures only. Legacy report for speculators and hedgers, then the finer reports for who stands behind them."""
    today = datetime.now(UTC).date()
    old = cftc("6dca-aqww", ["noncomm_positions_long_all", "noncomm_positions_short_all", "comm_positions_long_all", "comm_positions_short_all"], today - timedelta(days=5 * 366))
    new = {n: cftc(d, [f for pair in groups.values() for f in pair], today - timedelta(days=100)) for n, d, groups in
           (("financial", "gpe5-46if", FINANCIAL), ("physical", "72hh-3qpy", PHYSICAL))}
    return {"legacy": old, **new}


# ---------------------------------------------------------------- prices

def cboe(code: str, since: str = "2015-01-01") -> Line:
    """Closing values published by Cboe for its own indices and the ones it lists options on."""
    rows = table(fetch(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{code}_History.csv").text)
    last = "CLOSE" if "CLOSE" in rows[0] else code
    return line((d, v) for r in rows if (v := number(r[last])) and (d := us_date(r["DATE"])) >= since)


def parse_eia(raw: str, since: str = "2015-01-01") -> Line:
    """One row a week, from Monday to Friday."""
    out = []
    for y, m, d, cells in re.findall(r"class='B6'>(?:&nbsp;)*\s*(\d{4})\s+(\w{3})-\s*(\d{1,2})\s+to[^<]*</td>(.*?)</tr>", raw, re.S):
        monday = date(int(y), MONTHS[m.lower()], int(d))
        for i, c in enumerate(re.findall(r"class='B3'>([^<]*)<", cells)[:5]):
            v = number(c)
            if v is not None:
                out.append(((monday + timedelta(days=i)).isoformat(), v))
    return line((t, v) for t, v in out if t >= since)


def eia(kind: str, code: str) -> Line:
    page = f"https://www.eia.gov/dnav/{kind}/hist/" + (f"LeafHandler.ashx?n=PET&s={code}&f=D" if kind == "pet" else f"{code}D.htm")
    got = parse_eia(fetch(page).text)
    if not got["t"]:
        raise ConnectionError("eia.gov sent an empty page")
    return got


def ecb(path: str, since: str | None = None) -> dict[str, Line]:
    """Series of the ECB data portal, by key."""
    rows = table(fetch(f"https://data-api.ecb.europa.eu/service/data/{path}", {"format": "csvdata", "detail": "dataonly", **({"startPeriod": since} if since else {})}).text)
    out: dict[str, list] = {}
    for r in rows:
        if (v := number(r["OBS_VALUE"])) is not None:
            out.setdefault(r["KEY"], []).append((r["TIME_PERIOD"], v))
    return {k: line(v) for k, v in out.items()}


def currencies(since: str) -> dict[str, Line]:
    """Dollar pairs worked out from the ECB reference rates, all fixed at the same time of day."""
    got = {k.split(".")[2]: dict(zip(v["t"], v["v"], strict=True)) for k, v in ecb("EXR/D.USD+JPY+GBP+CHF+CAD+AUD+CNY.EUR.SP00.A", since).items()}
    usd = got["USD"]
    pairs = {"EURUSD": line(usd.items())}
    for c in ("JPY", "CHF", "CAD", "CNY"):
        pairs[f"USD{c}"] = line((d, v / usd[d]) for d, v in got[c].items() if d in usd)
    for c in ("GBP", "AUD"):
        pairs[f"{c}USD"] = line((d, usd[d] / v) for d, v in got[c].items() if d in usd)
    return pairs


def euro() -> dict:
    """Curve of the best rated euro area states, deposit rate of the ECB, inflation of the euro area."""
    curve_ = ecb("YC/B.U2.EUR.4F.G_N_A.SV_C_YM." + "+".join(f"SR_{t}" for t in ("3M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y")), f"{datetime.now(UTC).year - 5}-01-01")
    rate = ecb("FM/D.U2.EUR.4F.KR.DFR.LEV", "2015-01-01")
    prices = ecb("HICP/M.U2.N.000000+XEF000.4D0.ANR", "2015-01-01")
    return {"curve": {k.rsplit("_", 1)[1]: v for k, v in curve_.items()}, "deposit": next(iter(rate.values())),
            "prices": prices.get("HICP.M.U2.N.000000.4D0.ANR"), "core": prices.get("HICP.M.U2.N.XEF000.4D0.ANR")}
