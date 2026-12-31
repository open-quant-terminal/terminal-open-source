"""What each tile of the macro screen shows. One function a source: a source that fails only empties its own tiles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from . import connectors
from . import macro_sources as src
from . import macro_stats as st
from .macro import cached

Line = dict[str, list]


def page(name: str, hours: float, build, shape) -> dict:
    """Read a source through the local copy, then shape it. Says when it was read and what went wrong."""
    got = cached(name, hours, build)
    out = {"at": got["at"], "error": got.get("error"), "ok": False}
    if got["data"]:
        try:
            out |= {"ok": True, **shape(got["data"])}
        except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError) as e:
            out |= {"error": f"unexpected content ({type(e).__name__})"}
    return out


LATE = {"day": 10, "week": 16, "month": 100, "quarter": 215}  # days after which a new figure should have come


def key(name: str, x: Line, unit: str = "", digits: int = 2, group: str = "", source: str = "", published: str | None = None, every: str = "day") -> dict | None:
    s = st.summary(x)
    if s:  # a quarter is dated by its last day even before it is over; and a source that stopped answering with new figures says so
        today = datetime.now(UTC).date().isoformat()
        s = {**s, "date": min(s["date"], today), "late": (datetime.fromisoformat(today) - datetime.fromisoformat(s["date"])).days > LATE[every]}
    return s and {"id": name, "unit": unit, "digits": digits, "group": group, "source": source, "published": published, "every": every, **s}


def keys(*rows) -> list[dict]:
    return [r for r in rows if r]


def lines(rows: dict[str, Line], size: int = 700) -> dict:
    """Several series on the dates of the first one."""
    first = next(iter(rows.values()))
    t = st.thin({"t": first["t"], "v": first["t"]}, size)["t"]
    known = {k: dict(zip(x["t"], x["v"], strict=True)) for k, x in rows.items()}
    return {"t": t, **{k: [known[k].get(d) for d in t] for k in rows}}


# ---------------------------------------------------------------- curve

SURFACE = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
AGO = {"day": None, "week": {"days": 7}, "month": {"months": 1}, "quarter": {"months": 3}, "half": {"months": 6}, "year": {"months": 12}}


def curve() -> dict:
    with ThreadPoolExecutor(2) as pool:
        nominal, real = pool.map(lambda k: src.curve(k, cached), ("nominal", "real"))
    out = {"at": nominal["at"], "error": nominal["error"] or real["error"], "ok": False}
    return out | {"ok": True, **shape_curve(nominal["data"], real["data"])} if nominal["data"] else out


def pick(days: dict, tenor: float) -> Line:
    rows = [(d, r[tenor]) for d, r in days.items() if tenor in r]
    return {"t": [r[0] for r in rows], "v": [r[1] for r in rows]}


def shape_curve(days: dict[str, dict[float, float]], real: dict[str, dict[float, float]] | None) -> dict:
    real = real or {}
    t = list(days)
    last = t[-1]

    def then(book: dict, ago: dict | None) -> dict | None:
        names = list(book)
        i = len(names) - 2 if ago is None else st.before(names, st.back(names[-1], **ago)) if names else None
        return {"date": names[i], "row": book[names[i]]} if i is not None and i >= 0 else None

    tenors, real_tenors = sorted(days[last]), sorted(real[max(real)]) if real else []
    marks, real_marks = {k: then(days, a) for k, a in AGO.items()}, {k: then(real, a) for k, a in AGO.items()}
    y = {k: pick(days, k) for k in (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)}
    r = {k: pick(real, k) for k in (5.0, 10.0, 30.0)}

    def minus(a, b):
        return st.combine(a, b, lambda p, q: p - q)
    spreads = {"2s10s": minus(y[10.0], y[2.0]), "3m10y": minus(y[10.0], y[0.25]), "5s30s": minus(y[30.0], y[5.0]),
               "fly": st.combine(minus(y[5.0], y[2.0]), minus(y[10.0], y[5.0]), lambda a, b: a - b)}
    even = {k: minus(y[k], r[k]) for k in r if r[k]["t"]}
    later = st.combine(even[5.0], even[10.0], st.five_five) if len(even) > 1 else None
    f = st.forwards(days[last])
    moves = {}
    for k in AGO:
        old = marks[k]
        if old and {2.0, 10.0} <= set(old["row"]):
            short, long = days[last][2.0] - old["row"][2.0], days[last][10.0] - old["row"][10.0]
            moves[k] = {"since": old["date"], "short": short, "long": long, "name": st.move(short, long)}
    weekly = t[::-1][::5][::-1]
    out = {
        "date": last, "tenors": tenors, "today": [days[last][k] for k in tenors],
        "past": {k: {"date": m["date"], "v": [m["row"].get(x) for x in tenors]} for k, m in marks.items() if m},
        "real": {"date": max(real), "tenors": real_tenors, "today": [real[max(real)][k] for k in real_tenors],
                 "past": {k: {"date": m["date"], "v": [m["row"].get(x) for x in real_tenors]} for k, m in real_marks.items() if m}} if real else None,
        "even": {"tenors": list(even), "today": [x["v"][-1] for x in even.values()], "month": [st.change(x, months=1) for x in even.values()],
                 "date": next(iter(even.values()))["t"][-1]} if even else None,
        "spreads": [{"id": k, **st.summary(x, 20)} for k, x in spreads.items()], "moves": moves,
        "history": lines({"2s10s": spreads["2s10s"], "3m10y": spreads["3m10y"]}, 1000), "levels": lines({"2y": y[2.0], "10y": y[10.0], "30y": y[30.0]}, 1000),
        "split": lines({"nominal": y[10.0], "real": r[10.0], "even": even[10.0]}, 1000) if even else None,
        "forwards": {"years": list(f["year"]), "year": list(f["year"].values()), "zero": list(f["zero"].values()),
                     "named": [[n, f["rate"](a, b)] for n, a, b in (("6m6m", 0.5, 1.0), ("1y1y", 1.0, 2.0), ("2y1y", 2.0, 3.0), ("3y2y", 3.0, 5.0), ("5y5y", 5.0, 10.0), ("10y10y", 10.0, 20.0))]},
        "surface": {"t": weekly, "tenors": SURFACE, "v": [[days[d].get(k) for d in weekly] for k in SURFACE]},
        "keys": keys(key("y2", y[2.0], "%", 2, "rates", "Treasury", last), key("y10", y[10.0], "%", 2, "rates", "Treasury", last), key("y30", y[30.0], "%", 2, "rates", "Treasury", last),
                     key("2s10s", spreads["2s10s"], "pt", 2, "rates", "Treasury", last), key("3m10y", spreads["3m10y"], "pt", 2, "rates", "Treasury", last),
                     r[10.0]["t"] and key("real10", r[10.0], "%", 2, "rates", "Treasury", last), even and key("even10", even[10.0], "%", 2, "inflation", "Treasury", last),
                     later and key("later", later, "%", 2, "inflation", "Treasury", last))}
    if later:
        out["later"] = {"value": later["v"][-1], "date": later["t"][-1]}
    return out


def auctions() -> dict:
    """Each sale against the last ones of the same bond."""
    def shape(rows):
        seen: dict[tuple, list] = {}
        for a in reversed(rows):
            past = seen.setdefault((a["kind"], a["term"]), [])
            a["usual"] = sum(p["cover"] for p in past[-6:]) / len(past[-6:]) if len(past) >= 3 else None
            a["usual_dealers"] = sum(p["dealers"] for p in past[-6:]) / len(past[-6:]) if len(past) >= 3 else None
            past.append(a)
        return {"rows": rows[:24]}
    return page("auctions", 3, src.auctions, shape)


def euro() -> dict:
    def shape(d):
        at = {float(k[:-1]) / (12 if k.endswith("M") else 1): v for k, v in d["curve"].items()}
        ten = sorted(at)
        year = [x["v"][i] if (i := st.before(x["t"], st.back(x["t"][-1], months=12))) is not None else None for x in (at[k] for k in ten)]
        slope = st.combine(at[10.0], at[2.0], lambda a, b: a - b)
        prices = {"t": [f"{t}-01" for t in d["prices"]["t"]], "v": d["prices"]["v"]}
        core = {"t": [f"{t}-01" for t in d["core"]["t"]], "v": d["core"]["v"]} if d["core"] else None
        return {"date": at[10.0]["t"][-1], "tenors": ten, "today": [at[k]["v"][-1] for k in ten], "year": year, "deposit": d["deposit"]["v"][-1], "slope": slope["v"][-1],
                "ten": st.thin(at[10.0], 400), "two": st.thin(at[2.0], 400), "prices": {"date": prices["t"][-1], "value": prices["v"][-1], "core": core and core["v"][-1]},
                "keys": keys(key("bce", d["deposit"], "%", 2, "rates", "ECB"), key("eu10", at[10.0], "%", 2, "rates", "ECB"), key("hicp", prices, "%", 1, "inflation", "ECB", every="month"))}
    return page("euro", 12, src.euro, shape)


# ---------------------------------------------------------------- prices and work

def price_rows(book: dict[str, Line], names: tuple[str, ...], raw: dict[str, str] | None = None) -> list[dict]:
    """Yearly rate over 12, 6 and 3 months, and the last month alone. The 12 month figure uses the unadjusted index where the agency does."""
    out = []
    for n in names:
        if n in book:
            year = st.growth(book[(raw or {}).get(n, n)], 12)
            rates = {k: st.growth(book[n], m) for k, m in (("half", 6), ("quarter", 3))} | {"month": st.growth(book[n], 1, False)}
            now = book[n]["t"][-1]
            out.append({"id": n, "date": now, "year": year["v"][-1] if year["t"] and year["t"][-1] == now else None,
                        **{k: x["v"][-1] if x["t"] and x["t"][-1] == now else None for k, x in rates.items()},
                        "path": [dict(zip(year["t"], year["v"], strict=True)).get(t) for t in book["core"]["t"][-25:]], "months": book["core"]["t"][-25:]})
    return out


BLS_RAW = {k: f"{k}_raw" for k in ("cpi", "core", "goods", "services", "shelter", "other_services", "food", "energy")}


def prices() -> dict:
    def shape(b):
        year, core = st.growth(b["cpi_raw"], 12), st.growth(b["core_raw"], 12)
        return {"rows": price_rows(b, ("cpi", "core", "goods", "services", "shelter", "other_services", "food", "energy", "ppi", "ppi_core"), BLS_RAW), "date": b["cpi"]["t"][-1],
                "history": lines({"core": core, "cpi": year, "fast": st.growth(b["core"], 3)}),
                "keys": keys(key("cpi", year, "%", 1, "inflation", "BLS", every="month"), key("core_cpi", core, "%", 1, "inflation", "BLS", every="month"))}
    return page("labour", 6, src.labour, shape)


def spending() -> dict:
    def shape(d):
        b = d["series"]
        core, year = st.growth(b["core"], 12), st.growth(b["pce"], 12)
        return {"published": d["published"], "date": b["core"]["t"][-1], "rows": price_rows(b, ("pce", "core", "supercore")), "history": lines({"core": st.last_years(core, 10), "pce": year}),
                "saving": st.last_years(b["saving"], 10), "real": st.last_years(st.growth(b["real"], 12), 10),
                "keys": keys(key("core_pce", core, "%", 1, "inflation", "BEA", d["published"], "month"), key("saving", b["saving"], "%", 1, "growth", "BEA", d["published"], "month"),
                             key("real_spending", st.growth(b["real"], 12), "%", 1, "growth", "BEA", d["published"], "month"))}
    return page("bea_m", 12, lambda: src.bea("M", src.SPENDING), shape)


def jobs() -> dict:
    def shape(b):
        payrolls, alarm, wage = st.steps(b["payrolls"]), st.sahm(b["unemployment"]), st.growth(b["wage"], 12)
        ratio = st.combine(b["openings"], b["jobless"], lambda a, c: a / c)
        average = {"t": payrolls["t"][2:], "v": [sum(payrolls["v"][i - 2:i + 1]) / 3 for i in range(2, len(payrolls["v"]))]}
        return {"date": b["unemployment"]["t"][-1], "payrolls": {k: v[-25:] for k, v in payrolls.items()}, "average": average["v"][-1], "alarm": st.last_years(alarm, 9),
                "rates": lines({"unemployment": b["unemployment"], "underused": b["underused"]}), "wage": wage, "ratio": ratio,
                "table": keys(key("unemployment", b["unemployment"], "%", 1, every="month"), key("underused", b["underused"], "%", 1, every="month"), 
                              key("participation", b["participation"], "%", 1, every="month"),
                              key("prime", b["prime"], "%", 1, every="month"), key("wage", wage, "%", 1, every="month"), key("hours", b["hours"], "h", 1, every="month"),
                              key("openings", {"t": b["openings"]["t"], "v": [v / 1000 for v in b["openings"]["v"]]}, "M", 2, every="month"), key("ratio", ratio, "", 2, every="month"),
                              key("quits", b["quits"], "%", 1, every="month"), key("sahm", alarm, "pt", 2, every="month")),
                "keys": keys(key("unemployment", b["unemployment"], "%", 1, "jobs", "BLS", every="month"), key("payrolls", payrolls, "k", 0, "jobs", "BLS", every="month"),
                             key("wage", wage, "%", 1, "jobs", "BLS", every="month"), key("sahm", alarm, "pt", 2, "jobs", "BLS", every="month"))}
    return page("labour", 6, src.labour, shape)


def claims() -> dict:
    return page("claims", 6, src.claims, lambda b: {
        "date": b["first"]["t"][-1], "history": lines({"first": b["first"], "average": b["average"]}, 2000), "going": b["going"],
        "keys": keys(key("claims", b["average"], "k", 0, "jobs", "Department of Labor", every="week"))})


# ---------------------------------------------------------------- growth

def output() -> dict:
    def shape(d):
        b = d["series"]
        parts = [k for k in src.GROWTH if k not in ("gdp", "private")]
        recent = b["gdp"]["t"][-12:]
        at = {k: dict(zip(b[k]["t"], b[k]["v"], strict=True)) for k in b}
        return {"published": d["published"], "date": recent[-1], "t": recent, "gdp": [at["gdp"][q] for q in recent], "private": [at["private"].get(q) for q in recent],
                "parts": {k: [at[k].get(q) for q in recent] for k in parts},
                "keys": keys(key("gdp", b["gdp"], "%", 1, "growth", "BEA", d["published"], "quarter"), key("private", b["private"], "%", 1, "growth", "BEA", d["published"], "quarter"))}
    return page("bea_q", 12, lambda: src.bea("Q", src.GROWTH), shape)


def activity() -> dict:
    return page("chicago", 12, src.chicago, lambda b: {
        "date": b["average"]["t"][-1], "average": st.last_years(b["average"], 20), "parts": {k: b[k]["v"][-1] for k in ("production", "jobs", "households", "orders")}, "index": b["index"]["v"][-1],
        "keys": keys(key("activity", b["average"], "", 2, "growth", "Chicago Fed", every="month"))})


def industry() -> dict:
    def shape(d):
        b = d["series"]
        year = st.growth(b["output"], 12)
        return {"published": d["published"], "date": year["t"][-1], "history": lines({"output": year, "factories": st.growth(b["factories"], 12)}),
                "capacity": b["capacity"],
                "keys": keys(key("output", year, "%", 1, "growth", "Federal Reserve", d["published"], "month"),
                             key("capacity", b["capacity"], "%", 1, "growth", "Federal Reserve", d["published"], "month"))}
    return page("industry", 12, lambda: src.frb("G17", src.INDUSTRY), shape)


def shops() -> dict:
    def shape(d):
        b = d["series"]
        year = st.last_years(st.growth(b["total"], 12), 10)
        return {"published": d["published"], "date": year["t"][-1], "history": lines({"total": year, "control": st.growth(b["control"], 12)}),
                "month": {k: v[-13:] for k, v in st.growth(b["total"], 1, False).items()},
                "keys": keys(key("retail", year, "%", 1, "growth", "Census", d["published"], "month"))}
    return page("retail", 12, src.retail, shape)


def cycle() -> dict:
    """Where the economy stands: growth against its trend, inflation against its past year."""
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda x: cached(*x), (("chicago", 12, src.chicago), ("labour", 6, src.labour)))
    out = {"at": a["at"], "error": a.get("error") or b.get("error"), "ok": False}
    if a["data"] and b["data"]:
        core = b["data"]["core"]
        push = st.combine(st.growth(core, 3), st.growth(core, 12), lambda q, y: q - y)
        path = st.regime(a["data"]["average"], push)
        out |= {"ok": bool(path), "path": path}
    return out


# ---------------------------------------------------------------- central bank and money

def reserve() -> dict:
    def shape(d):
        b = {k: {"t": x["t"], "v": [v / 1000 for v in x["v"]]} for k, x in d["series"].items()}  # billions
        drained = st.combine(b["cash"], b["reverse"], lambda p, q: p + q)
        net = st.combine(b["assets"], drained, lambda p, q: p - q)
        sides = {"assets": ("assets", "treasuries", "mortgages", "loans", "repos"), "debts": ("reserves", "currency", "cash", "reverse", "foreign")}

        def item(k: str, side: str) -> dict:
            x = b[k]
            return {"id": k, "side": side, "value": x["v"][-1], "week": x["v"][-1] - x["v"][-2], "month": st.change(x, days=28), "year": st.change(x, months=12),
                    "line": st.thin(st.last_years(x, 2), 60)["v"]}
        table = [item(k, side) for side, names in sides.items() for k in names]
        return {"published": d["published"], "date": net["t"][-1], "table": table, "history": lines({"net": net, "assets": b["assets"], "reserves": b["reserves"]}, 1100),
                "net": st.summary(net),
                "keys": keys(*(key(k, x, "B", 0, "money", "Federal Reserve", d["published"], "week") for k, x in (("net", net), ("assets", b["assets"]), ("reserves", b["reserves"]))))}
    return page("reserve", 6, lambda: src.frb("H41", src.BALANCE), shape)


def money() -> dict:
    def shape(d):
        year = st.growth(d["series"]["m2"], 12)
        return {"published": d["published"], "date": year["t"][-1], "year": year, "level": d["series"]["m2"]["v"][-1],
                "keys": keys(key("m2", year, "%", 1, "money", "Federal Reserve", d["published"], "month"))}
    return page("money", 12, lambda: src.frb("H6", {"m2": "M2.M"}), shape)


def funding() -> dict:
    def shape(b):
        gap = st.combine(b["secured"], b["funds"], lambda p, q: 100 * (p - q))
        return {"date": b["secured"]["t"][-1], "low": b["low"]["v"][-1], "high": b["high"]["v"][-1], "history": lines({k: st.last_years(b[k], 3) for k in ("secured", "funds", "low", "high")}, 760),
                "gap": st.last_years(gap, 3), "tail": 100 * (b["tail"]["v"][-1] - b["secured"]["v"][-1]),
                "keys": keys(key("funds", b["funds"], "%", 2, "money", "New York Fed", b["funds"]["t"][-1]), key("sofr", b["secured"], "%", 2, "money", "New York Fed", b["secured"]["t"][-1]),
                             key("gap", gap, "bp", 0, "money", "New York Fed", gap["t"][-1]))}
    return page("overnight", 3, src.overnight, shape)


def parked() -> dict:
    return page("reverse_repo", 3, src.reverse_repo, lambda b: {"date": b["t"][-1], "history": st.thin(b, 1200), "keys": keys(key("parked", b, "B", 1, "money", "New York Fed", b["t"][-1]))})


def treasury_cash() -> dict:
    return page("treasury_cash", 3, src.treasury_cash, lambda b: {"date": b["t"][-1], "history": b, "keys": keys(key("cash", b, "B", 0, "money", "Treasury"))})


# ---------------------------------------------------------------- credit and stress

def conditions() -> dict:
    return page("conditions", 12, src.conditions, lambda b: {
        "date": b["index"]["t"][-1], "history": lines({k: st.last_years(b[k], 20) for k in ("index", "adjusted")}, 1100), "parts": {k: b[k]["v"][-1] for k in ("risk", "credit", "leverage")},
        "keys": keys(key("conditions", b["index"], "", 2, "stress", "Chicago Fed", every="week"))})


def stress() -> dict:
    def shape(b):
        parts = [k for k in src.STRESS if k != "index"]
        return {"date": b["index"]["t"][-1], "history": st.thin(b["index"], 1300), "recent": {k: v[-260:] for k, v in b["index"].items()},
                "parts": [{"id": k, "value": b[k]["v"][-1], "month": st.change(b[k], months=1), "rank": st.rank(st.last_years(b[k], 10)["v"])} for k in parts],
                "keys": keys(key("stress", b["index"], "", 2, "stress", "OFR"))}
    return page("stress", 6, src.stress, shape)


def bonds() -> dict:
    def shape(b):
        b = {k: st.last_years(x, 25) for k, x in b.items()}
        return {"date": b["spread"]["t"][-1], "history": lines({"spread": b["spread"], "premium": b["premium"]}), "recession": {"t": b["recession"]["t"], "v": [100 * v for v in b["recession"]["v"]]},
                "keys": keys(key("spread", b["spread"], "pt", 2, "stress", "Federal Reserve", every="month"), key("premium", b["premium"], "pt", 2, "stress", "Federal Reserve", every="month"))}
    return page("bonds", 24, src.excess_bond_premium, shape)


def lending() -> dict:
    return page("lending", 24, lambda: src.frb("SLOOS", src.LENDING), lambda d: {
        "published": d["published"], "date": d["series"]["large"]["t"][-1], "history": lines({k: d["series"][k] for k in ("large", "small", "cards", "building")}),
        "keys": keys(key("banks", d["series"]["large"], "%", 1, "stress", "Federal Reserve", d["published"], "quarter"))})


VOLS = {"VIX9D": 9, "VIX": 30, "VIX3M": 93, "VIX6M": 182}


def volatility() -> dict:
    names = (*VOLS, "VVIX", "SKEW", "GVZ", "OVX")
    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(names, pool.map(lambda k: cached(f"cboe_{k.lower()}", 3, lambda: src.cboe(k)), names), strict=True))
    out = {"at": got["VIX"]["at"], "error": next((g["error"] for g in got.values() if g.get("error")), None), "ok": bool(got["VIX"]["data"])}
    if not out["ok"]:
        return out
    b = {k: g["data"] for k, g in got.items() if g["data"]}

    def then(x: Line, **ago) -> float | None:
        i = st.before(x["t"], st.back(x["t"][-1], **ago))
        return None if i is None else x["v"][i]
    term = [k for k in VOLS if k in b]
    out |= {"date": b["VIX"]["t"][-1], "term": {"days": [VOLS[k] for k in term], "today": [b[k]["v"][-1] for k in term],
                                                "week": [then(b[k], days=7) for k in term], "month": [then(b[k], months=1) for k in term]},
            "history": st.thin(b["VIX"], 1000), "table": keys(*(key(k.lower(), b[k], "", 1) for k in ("VIX", "VVIX", "SKEW", "GVZ", "OVX") if k in b)),
            "keys": keys(key("vix", b["VIX"], "", 1, "stress", "Cboe", b["VIX"]["t"][-1]))}
    if "VIX3M" in b:
        out["ratio"] = st.last_years(st.combine(b["VIX"], b["VIX3M"], lambda p, q: p / q), 3)
    return out


# ---------------------------------------------------------------- positions

def positioning() -> dict:
    def shape(d):
        books: dict[str, dict[str, list]] = {k: {} for k in d}
        for name, rows in d.items():
            for r in rows:
                books[name].setdefault(r["cftc_contract_market_code"].strip(), []).append(r)
        out = []
        for code, label, group in src.FUTURES:
            fine, groups = (books["financial"], src.FINANCIAL) if code in books["financial"] else (books["physical"], src.PHYSICAL)
            row = st.positions(books["legacy"].get(code, []), groups, fine.get(code, []))
            if row:
                out.append({"code": code, "label": label, "group": group, **row})
        return {"date": max(r["date"] for r in out), "rows": out}
    return page("positions", 6, src.positions, shape)


# ---------------------------------------------------------------- cross assets

def coin(pair: str) -> Line:
    df = connectors.crypto(f"kraken:{pair}", "1d", 720)
    return src.line((t.date().isoformat(), float(c)) for t, c in zip(df["timestamp"], df["close"], strict=True))


ASSETS = [
    ("spx", "S&P 500", "equity", "Cboe", 2, lambda: src.cboe("SPX")),
    ("rut", "Russell 2000", "equity", "Cboe", 2, lambda: src.cboe("RUT")),
    ("dow", "Dow Jones / 100", "equity", "Cboe", 2, lambda: src.cboe("DJX")),
    ("dollar", "Dollar index", "currency", "Federal Reserve", 2, lambda: src.frb("H10", {"d": "JRXWTFB_N.B"}, "2015-01-01")["series"]["d"]),
    ("wti", "WTI", "energy", "EIA", 2, lambda: src.eia("pet", "RWTC")),
    ("brent", "Brent", "energy", "EIA", 2, lambda: src.eia("pet", "RBRTE")),
    ("gas", "Natural gas", "energy", "EIA", 2, lambda: src.eia("ng", "rngwhhd")),
    ("gold", "Gold (PAXG)", "metal", "Kraken", 0, lambda: coin("PAXG/USD")),
    ("btc", "Bitcoin", "crypto", "Kraken", 0, lambda: coin("BTC/USD")),
    ("eth", "Ether", "crypto", "Kraken", 0, lambda: coin("ETH/USD"))]
PAIRS = {"EURUSD": 4, "GBPUSD": 4, "AUDUSD": 4, "USDJPY": 2, "USDCHF": 4, "USDCAD": 4, "USDCNY": 4}
MATRIX = ("spx", "rut", "vix", "us2", "us10", "us30", "dollar", "EURUSD", "USDJPY", "gold", "wti", "gas", "btc", "eth")


def assets() -> dict:
    jobs_ = {k: (lambda k=k, f=f: cached(f"px_{k}", 3, f)) for k, _, _, _, _, f in ASSETS}
    jobs_ |= {"fx": lambda: cached("px_fx", 6, lambda: src.currencies("2023-01-01")), "curve": lambda: src.curve("nominal", cached), "vix": lambda: cached("cboe_vix", 3, lambda: src.cboe("VIX")),
              "vix3m": lambda: cached("cboe_vix3m", 3, lambda: src.cboe("VIX3M")), "stress": lambda: cached("stress", 6, src.stress)}
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(jobs_, pool.map(lambda f: f(), jobs_.values()), strict=True))
    lines_: dict[str, Line] = {}
    rows = []

    def add(k, label, group, source, digits, x, what="price"):
        if x and len(x["t"]) > 30:
            lines_[k] = x
            rows.append({"id": k, "label": label, "group": group, "source": source, "digits": digits, "what": what, **st.performance(x)})
    for k, label, group, source, digits, _ in ASSETS[:3]:
        add(k, label, group, source, digits, got[k]["data"])
    if got["curve"]["data"]:
        for k, label, years in (("us2", "US 2Y", 2.0), ("us10", "US 10Y", 10.0), ("us30", "US 30Y", 30.0)):
            y = pick(got["curve"]["data"], years)
            add(k, label, "rates", "Treasury", 2, st.bond_returns({n: v[-3000:] for n, v in y.items()}, years), "estimate")
            rows[-1]["value"] = y["v"][-1]  # the yield is what people read, the return is estimated from it
    for k, label, group, source, digits, _ in ASSETS[3:4]:
        add(k, label, group, source, digits, got[k]["data"])
    for k, digits in PAIRS.items():
        add(k, f"{k[:3]}/{k[3:]}", "currency", "ECB", digits, (got["fx"]["data"] or {}).get(k))
    for k, label, group, source, digits, _ in ASSETS[4:]:
        add(k, label, group, source, digits, got[k]["data"])
    if got["vix"]["data"]:
        lines_["vix"] = got["vix"]["data"]
    source_of = {k: s for k, _, _, s, _, _ in ASSETS} | {"fx": "ECB", "curve": "Treasury", "vix": "Cboe", "vix3m": "Cboe", "stress": "OFR"}
    out = {"at": min((g["at"] for g in got.values() if g["at"]), default=None), "ok": bool(rows), "error": None, "rows": rows, "down": sorted({source_of[k] for k, g in got.items() if g.get("error")})}
    if "spx" in lines_:
        names = [k for k in MATRIX if k in lines_]
        moves = st.returns({k: lines_[k] for k in names}, lines_["spx"]["t"])
        out |= {"date": lines_["spx"]["t"][-1], "matrix": {"names": names, "63": st.correlations(moves, 63), "252": st.correlations(moves, 252)}}
        if "us10" in names:
            out["together"] = st.thin(st.rolling_correlation(moves, "spx", "us10"), 1000)
        if all(got[k]["data"] for k in ("rut", "vix", "vix3m", "stress")):
            a = st.appetite(lines_["spx"], got["rut"]["data"], got["vix"]["data"], got["vix3m"]["data"], got["stress"]["data"]["credit"])
            if a:
                out["appetite"] = {**a, "line": st.thin(a["line"], 1000)}
                out["keys"] = keys(key("appetite", a["line"], "", 0, "stress", "Terminal", a["date"]))
    return out


PARTS = {"curve": curve, "auctions": auctions, "euro": euro, "prices": prices, "spending": spending, "jobs": jobs, "claims": claims, "output": output, "activity": activity, "industry": industry,
         "shops": shops, "cycle": cycle, "reserve": reserve, "money": money, "funding": funding, "parked": parked, "cash": treasury_cash, "conditions": conditions, "stress": stress, "bonds": bonds,
         "lending": lending, "volatility": volatility, "positioning": positioning, "assets": assets}
