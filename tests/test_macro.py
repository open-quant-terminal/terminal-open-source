import json
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from openterminal import macro, macro_pages, macro_sources, macro_stats


def line(rows):
    return {"t": [r[0] for r in rows], "v": [r[1] for r in rows]}


def months(values, year=2024):
    return line([(f"{year + i // 12}-{i % 12 + 1:02d}-01", v) for i, v in enumerate(values)])


def weekdays(n, end="2026-12-29"):
    out, d = [], date.fromisoformat(end)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return out[::-1]


# ---------------------------------------------------------------- readers

def test_treasury_file_follows_its_own_columns():
    got = macro_sources.parse_curve('Date,"1 Mo","1.5 Month","10 Yr"\n12/29/2026,4.34,4.43,5.07\n12/28/2026,4.30,,5.04\n')
    assert got["2026-12-29"] == {0.083333: 4.34, 0.125: 4.43, 10.0: 5.07}
    assert got["2026-12-28"] == {0.083333: 4.30, 10.0: 5.04}  # a hole stays a hole


@pytest.mark.parametrize(("day", "code", "quiet"), [((1, 1), 404, True), ((1, 1), 500, False), ((3, 2), 404, False)])
def test_the_treasury_file_of_a_new_year_may_not_exist_yet(monkeypatch, day, code, quiet):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, *day, 12, tzinfo=tz)

    def fetch(url, params):
        if "/2027/" in url:
            raise ConnectionError(f"home.treasury.gov answered {code}")
        return type("R", (), {"text": 'Date,"10 Yr"\n12/31/2026,5.21\n'})

    def cached(name, hours, build):
        try:
            return {"at": "now", "data": build()}
        except ConnectionError as e:
            return {"at": "now", "data": None, "error": str(e)}

    monkeypatch.setattr(macro_sources, "datetime", Clock)
    monkeypatch.setattr(macro_sources, "fetch", fetch)
    got = macro_sources.curve("nominal", cached)
    assert got["data"] == {"2026-12-31": {10.0: 5.21}} and (got["error"] is None) == quiet


def test_fed_file_leaves_missing_days_out():
    raw = ('<kf:Series FREQ="9" SERIES_NAME="A.B" X="1"><frb:Obs OBS_STATUS="A" OBS_VALUE="1.5" TIME_PERIOD="2026-01-02" /><frb:Obs OBS_STATUS="ND" OBS_VALUE="-9999" TIME_PERIOD="2026-01-05" />'
           '</kf:Series><kf:Series SERIES_NAME="C.D"><frb:Obs OBS_STATUS="A" OBS_VALUE="7" TIME_PERIOD="2026-01-06" /></kf:Series>')
    assert macro_sources.parse_frb(raw, {"x": "A.B"}, "2000-01-01") == {"x": {"t": ["2026-01-02"], "v": [1.5]}}
    with pytest.raises(ValueError, match="gone"):
        macro_sources.parse_frb(raw, {"x": "Z"}, "2000-01-01")


def test_labour_file():
    reply = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": "LNS14000000", "data": [
        {"year": "2025", "period": "M11", "value": "4.5"}, {"year": "2025", "period": "M10", "value": "-"}, {"year": "2025", "period": "M13", "value": "4.2"}]}]}}
    assert macro_sources.parse_bls(reply) == {"unemployment": {"t": ["2025-11-01"], "v": [4.5]}}
    with pytest.raises(ConnectionError, match="threshold"):
        macro_sources.parse_bls({"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"]})


def test_labour_series_are_asked_25_at_a_time(monkeypatch):
    asked = []

    class Reply:
        def json(self):
            return {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": i, "data": [{"year": "2025", "period": "M11", "value": "1"}]} for i in asked[-1]]}}
    monkeypatch.setattr(macro_sources, "fetch", lambda *a, **k: asked.append(k["json"]["seriesid"]) or Reply())
    assert set(macro_sources.labour()) == set(macro_sources.LABOUR) and max(map(len, asked)) <= 25  # limit of a request without a key


def test_accounts_file():
    got = macro_sources.parse_bea(['A191RL,2026Q3,"4.3"', 'XX,2026Q3,"1"', 'DPCERG,2026M11,"1,132.8"'], {"gdp": "A191RL", "pce": "DPCERG"})
    assert got == {"gdp": {"t": ["2026-07-01"], "v": [4.3]}, "pce": {"t": ["2026-11-01"], "v": [1132.8]}}


def test_retail_file():
    raw = ('CATEGORIES\ncat_idx,cat_code,cat_desc,cat_indent\n1,44X72,"a: b",0\n4,44W72,c,0\n\n\nDATA TYPES\ndt_idx,dt_code,dt_desc,dt_unit\n1,SM,s,MLN$\n2,MPCSM,p,PCT\n\n\n'
           'TIME PERIODS\nper_idx,per_name\n1,Oct-2026\n2,Nov-2026\n\n\nDATA UPDATED ON\nWednesday, 16-Dec-26 07:30:39 EST\n\n\n'
           'DATA\nper_idx,cat_idx,dt_idx,et_idx,geo_idx,is_adj,val\n1,1,1,0,1,1,700\n2,1,1,0,1,1,701\n2,1,1,0,1,0,999\n2,1,2,0,1,1,0.1\n2,4,1,0,1,1,NA\n')
    got = macro_sources.parse_marts(raw.replace("\n", "\r\n"))
    assert got == {"published": "2026-12-16", "series": {"total": {"t": ["2026-10-01", "2026-11-01"], "v": [700.0, 701.0]}, "control": {"t": [], "v": []}}}


def test_oil_page_gives_each_day_its_date():
    raw = ("<tr><td class='B6'>&nbsp;&nbsp;2026 Dec-28 to Jan- 1</td> <td class='B3'>84.47</td> <td class='B3'></td> <td class='B3'>-</td> <td class='B3'></td> <td class='B3'>86.64</td> </tr>"
           "<tr><td class='B6'>&nbsp;&nbsp;1998 Jan- 5 to Jan- 9</td><td class='B3'>1</td></tr>")
    assert macro_sources.parse_eia(raw) == {"t": ["2026-12-28", "2027-01-01"], "v": [84.47, 86.64]}


def test_claims_file():
    raw = ("<week><weekEnded>11/28/2026</weekEnded><InitialClaims><SA>181,000</SA><SA4WK>194,000</SA4WK></InitialClaims><ContinuedClaims><SA>1,653,000</SA></ContinuedClaims></week>"
           "<week><weekEnded>12/05/2026</weekEnded><InitialClaims><SA></SA></InitialClaims></week>")
    got = macro_sources.parse_claims(raw)
    assert got["first"] == {"t": ["2026-11-28"], "v": [181.0]} and got["average"]["v"] == [194.0] and got["going"]["v"] == [1653.0]


def test_new_york_calendar_hours_and_agencies():
    raw = ('<td width="104" class="somatdR dirColL">\n<div>13\n<br/><span><a href="https://www.bls.gov/cpi" target="_NEW">Consumer Price Index</a><br/>(08:30)<br/><br/>'
           '<a href="https://www.x.org">Budget</a><br/>(02:00)<br/><a href="https://www.bea.gov/gdp">GDP</a><br/>(08:30)</span></div></td>')
    got = macro_sources.parse_econ_calendar(raw, 2027, 1)
    assert [(e["title"], e["time"][:16]) for e in got] == [("Consumer Price Index", "2027-01-13T13:30"), ("Budget", "2027-01-13T19:00")]


def test_census_calendar():
    raw = ('<td height="20"><a href="/retail">Advance Monthly Sales for Retail and Food Services</a></td>\n '
           '<td sorttable_customkey="202701150830">January 15, 2027</td>\n<td>8:30 AM</td>\n<td>December 2026</td>')
    got = macro_sources.parse_census(raw)
    assert got[0]["time"] == "2027-01-15T13:30:00+00:00" and got[0]["title"].endswith("Food Services, December 2026") and macro.HIGH.search(got[0]["title"])


def test_auction_without_result_is_left_out():
    row = {"bidToCoverRatio": "2.47", "highYield": "4.864", "indirectBiddersCompetitiveParAwarded": "38", "directBiddersCompetitiveParAwarded": "22", "primaryDealersCompetitiveParAwarded": "40",
           "competitiveAuctionCloseDate": "2026-12-28T00:00:00", "originalSecurityTerm": "2-Year", "offeringAmount": "69000000000"}
    got = macro_sources.parse_auction(row, "Note")
    assert got["dealers"] == 0.4 and got["size"] == 69 and got["cover"] == 2.47
    assert macro_sources.parse_auction({**row, "highYield": ""}, "Note") is None


# ---------------------------------------------------------------- arithmetic

def test_past_dates():
    assert macro_stats.back("2026-03-31", months=1) == "2026-02-28" and macro_stats.back("2026-01-15", months=13) == "2024-12-15" and macro_stats.back("2026-12-31", months=12) == "2025-12-31"
    x = line([("2026-01-02", 1), ("2026-01-05", 2), ("2026-02-06", 5)])
    assert macro_stats.change(x, months=1) == 3 and macro_stats.change(x, months=12) is None


def test_rank_and_score():
    assert macro_stats.rank(list(range(20)) + [100]) == 100 and macro_stats.rank([5] * 21) == 50 and macro_stats.rank([1, 2]) is None
    v = [float(i) for i in range(21)]
    assert macro_stats.score(v) == pytest.approx((20 - 10) / np.std(v, ddof=1)) and macro_stats.score([3.0] * 21) is None


def test_growth_never_fills_a_missing_month():
    x = months([100 * 1.01 ** i for i in range(30)])
    assert macro_stats.growth(x, 12)["v"][-1] == pytest.approx(100 * (1.01 ** 12 - 1))
    assert macro_stats.growth(x, 3)["v"][-1] == pytest.approx(100 * (1.01 ** 12 - 1)) and macro_stats.growth(x, 1, False)["v"][-1] == pytest.approx(1)
    holed = {k: v[:10] + v[11:] for k, v in x.items()}  # November 2024 is missing
    t = macro_stats.growth(holed, 12)["t"]
    assert "2025-10-01" in t and "2025-11-01" not in t and "2025-12-01" in t
    assert "2024-12-01" not in macro_stats.steps(holed)["t"]


def test_sahm():
    flat = macro_stats.sahm(months([4.0] * 20))
    assert flat["v"][-1] == 0
    up = macro_stats.sahm(months([4.0] * 17 + [4.3, 4.6, 4.9]))
    assert up["v"][-1] == pytest.approx(0.6)


def test_forwards_of_a_flat_curve_are_flat():
    f = macro_stats.forwards({k: 4.0 for k in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)})
    assert f["rate"](5, 10) == pytest.approx(4) and all(v == pytest.approx(4) for v in f["zero"].values())
    up = macro_stats.forwards({0.5: 3.0, 1.0: 3.2, 2.0: 3.5, 5.0: 4.0, 10.0: 4.5, 30.0: 5.0})
    z = up["zero"]
    assert z[10.0] > 4.5 and (1 + z[10.0] / 200) ** 20 == pytest.approx((1 + z[5.0] / 200) ** 10 * (1 + up["rate"](5, 10) / 200) ** 10)
    assert macro_stats.five_five(2.0, 2.0) == pytest.approx(2)


@pytest.mark.parametrize(("short", "long", "name"), [(-.2, -.05, "bull_steepener"), (.05, .2, "bear_steepener"), (-.05, -.2, "bull_flattener"), (.2, .05, "bear_flattener"),
                                                     (.1, .1, "bear_parallel"), (-.1, -.11, "bull_parallel"), (0, .01, "still"), (0, .02, "bear_steepener")])
def test_curve_moves(short, long, name):
    assert macro_stats.move(short, long) == name


def test_bond_loses_when_yields_rise():
    b = macro_stats.bond_returns(line([("2026-01-01", 4.0), ("2026-01-02", 4.1), ("2026-07-03", 4.1)]), 10)
    assert 100 * (b["v"][1] / 100 - 1) == pytest.approx(-0.80, abs=.02)  # about eight years of duration
    assert b["v"][2] / b["v"][1] - 1 == pytest.approx(.041 * 182 / 365)


def test_performance_uses_the_last_price_known():
    t = weekdays(300)
    x = {"t": t, "v": [100 * 1.001 ** i for i in range(300)]}
    p = macro_stats.performance(x)
    assert p["day"] == pytest.approx(.001) and p["week"] == pytest.approx(1.001 ** 5 - 1) and p["volatility"] == pytest.approx(0, abs=1e-9) and p["peak"] == 0
    assert p["ytd"] == pytest.approx(x["v"][-1] / x["v"][t.index("2025-12-31")] - 1) and p["year"] is not None


def test_correlation_ignores_days_without_a_quote():
    t = weekdays(120)
    rng = np.random.default_rng(0)
    a = 100 * np.exp(np.cumsum(rng.normal(0, .01, 120)))
    moves = macro_stats.returns({"a": {"t": t, "v": list(a)}, "b": {"t": t, "v": list(1 / a)}, "c": {"t": t[:40], "v": list(a[:40])}}, t)
    m = macro_stats.correlations(moves, 63)
    assert m[0][0] == pytest.approx(1) and m[0][1] == pytest.approx(-1, abs=.001) and m[0][2] is None


def test_appetite_does_not_look_ahead():
    t = weekdays(900)
    rng = np.random.default_rng(1)

    def walk(s, start):
        return start * np.exp(np.cumsum(rng.normal(0, s, 900)))
    book = [walk(.01, 100), walk(.012, 50), walk(.05, 18), walk(.03, 20), rng.normal(0, 1, 900)]
    full = macro_stats.appetite(*[{"t": t, "v": list(b)} for b in book])
    cut = macro_stats.appetite(*[{"t": t[:800], "v": list(b[:800])} for b in book])
    assert full["line"]["v"][full["line"]["t"].index(t[799])] == pytest.approx(cut["value"])
    assert 0 <= full["value"] <= 100 and full["value"] == pytest.approx(np.mean([p["rank"] for p in full["parts"].values()]))


def test_regime_names():
    got = macro_stats.regime(months([.2, .2, -.2, -.2]), months([1, -1, 1, -1]))
    assert [g["name"] for g in got] == ["overheating", "expansion", "stagflation", "slowdown"]


def futures(day, long, short, held=100):
    return {"cftc_contract_market_code": "1", "report_date_as_yyyy_mm_dd": day + "T00:00:00.000", "open_interest_all": str(held),
            "noncomm_positions_long_all": str(long), "noncomm_positions_short_all": str(short), "comm_positions_long_all": str(short), "comm_positions_short_all": str(long)}


def test_positions_count_weeks_in_days():
    start = date(2026, 6, 2)
    rows = [futures((start + timedelta(days=7 * i)).isoformat(), 10 + i, 10) for i in range(20)]
    rows += [futures("2026-10-16", 90, 10)]  # an extra report three days after the last one
    got = macro_stats.positions(rows, {"dealers": ("noncomm_positions_long_all", "noncomm_positions_short_all")}, rows)
    assert got["net"] == 80 and got["week"] == 80 - 18 and got["hedgers"] == -80 and got["contracts"] == 80 and got["behind"]["dealers"]["net"] == 80
    assert macro_stats.positions(rows[:3], {}, []) is None


# ---------------------------------------------------------------- pages

def test_a_broken_source_only_empties_its_own_tile(monkeypatch):
    def down():
        raise ConnectionError("site answered 500")
    monkeypatch.setattr(macro_sources, "claims", down)
    assert macro_pages.claims() == {"at": None, "error": "site answered 500", "ok": False}
    monkeypatch.setattr(macro_sources, "reverse_repo", lambda: {"odd": 1})
    got = macro_pages.parked()
    assert not got["ok"] and got["error"].startswith("unexpected content")


def test_curve_page():
    t = weekdays(700)
    days = {d: {k: 4 + k / 100 + i / 1000 for k in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)} for i, d in enumerate(t)}
    real = {d: {k: v - 2 for k, v in r.items() if k in (5.0, 10.0, 30.0)} for d, r in days.items()}
    got = macro_pages.shape_curve(days, real)
    assert got["date"] == t[-1] and got["even"]["today"] == pytest.approx([2, 2, 2]) and got["later"]["value"] == pytest.approx(2, abs=.01)
    assert got["spreads"][0]["id"] == "2s10s" and got["spreads"][0]["value"] == pytest.approx(.08) and got["moves"]["year"]["name"] == "bear_parallel"
    assert len(got["surface"]["v"]) == 10 and got["surface"]["t"][-1] == t[-1]
    assert macro_pages.shape_curve(days, None)["real"] is None


def test_calendar_joins_the_agencies(monkeypatch):
    from datetime import UTC, datetime
    soon = (datetime.now(UTC) + timedelta(days=3)).replace(hour=13, minute=30)
    book = {"ny_calendar": [{"time": soon.isoformat(), "title": "Consumer Price Index", "source": "New York Fed"}], "bea": [], "fed": [], "census_calendar": [], "upcoming_auctions": [],
            "fred": [{"time": f"{soon.date()}T00:00:00+00:00", "title": "Consumer Price Index", "source": "FRED", "all_day": True, "high": True}]}
    monkeypatch.setattr(macro, "cached", lambda name, hours, build: {"at": 1, "data": book[name]})
    monkeypatch.setattr(macro, "has_key", lambda k: True)
    got = macro.calendar()["events"]
    got = [e for e in got if e["source"] != "BLS"]
    assert [e["source"] for e in got] == ["New York Fed"] and got[0]["high"]


def test_pages_are_plain_json(monkeypatch):
    monkeypatch.setattr(macro_sources, "treasury_cash", lambda: line([(d, 800.0 + i) for i, d in enumerate(weekdays(300))]))
    got = json.loads(json.dumps(macro_pages.treasury_cash()))
    assert got["keys"][0]["value"] == 1099 and got["keys"][0]["change"] == 1
