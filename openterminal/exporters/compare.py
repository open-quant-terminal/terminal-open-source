"""Our trades as a sheet, and the comparison with the list of trades of another platform.

Prices are compared before costs: the terminal puts spread and slippage inside the price of its trades, the platforms do not.
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import datetime, timedelta
from html.parser import HTMLParser

import numpy as np
import pandas as pd

from ..engine import Costs, Result

FEW = 30  # under this number of trades, the comparison says little


def ours(r: Result, costs: Costs) -> list[dict]:
    f = costs.fill()
    return [{"entry_time": pd.Timestamp(t["entry_time"]).tz_convert(None).to_pydatetime(), "exit_time": pd.Timestamp(t["exit_time"]).tz_convert(None).to_pydatetime(), "side": t["side"],
             "entry": float(t["entry"] / (1 + t["side"] * f)), "exit": float(t["exit"] / (1 - t["side"] * f)), "size": t["size"], "pnl": t["pnl"], "reason": t["reason"], "paid_entry": t["entry"],
                 "paid_exit": t["exit"]}
            for t in r.trades_table()]


def sheet(trades: list[dict]) -> str:
    """CSV, times in UTC. market_*: price before costs, the one to compare with a platform."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["number", "entry_time_utc", "exit_time_utc", "side", "market_entry", "market_exit", "entry_with_costs", "exit_with_costs", "size", "pnl", "reason"])
    for k, t in enumerate(trades, 1):
        w.writerow([k, t["entry_time"].isoformat(sep=" "), t["exit_time"].isoformat(sep=" "), "long" if t["side"] > 0 else "short", *(f"{t[x]:.10g}" for x in ("entry", "exit", "paid_entry",
            "paid_exit", "size")),
                    f"{t['pnl']:.2f}", t["reason"]])
    return out.getvalue()


# ---------------------------------------------------------------- reading a platform file

class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(self.cell.strip())
            self.cell = None


def _text(raw: bytes) -> str:
    if raw[:2] == b"PK":
        raise ValueError("Ce fichier est un classeur Excel. Enregistre-le en CSV, puis envoie-le de nouveau.")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _rows(raw: bytes) -> list[list[str]]:
    text = _text(raw)
    if "<table" in text[:200_000].lower():
        t = _Table()
        t.feed(text)
        return [r for r in t.rows if r]
    first = "\n".join(text.splitlines()[:20])
    sep = max(";\t,", key=first.count)
    return [[x.strip() for x in r] for r in csv.reader(io.StringIO(text), delimiter=sep) if any(x.strip() for x in r)]


def amount(x: str) -> float:
    """1,234.50 or 1 234,50 or (12.5) or $5."""
    s = re.sub(r"[^\d.,()-]", "", str(x))
    minus = s.startswith("(") or "-" in s
    s = re.sub(r"[()-]", "", s)
    if "," in s and "." in s:
        s = s.replace("," if s.rfind(".") > s.rfind(",") else ".", "").replace(",", ".")
    elif s.count(",") == 1:
        s = s.replace(",", ".") if len(s.split(",")[1]) != 3 or s.startswith("0,") else s.replace(",", "")
    elif s.count(",") > 1 or s.count(".") > 1:
        s = s.replace(",", "") if "," in s else s.replace(".", "")
    try:
        return -float(s) if minus else float(s)
    except ValueError:
        return float("nan")


_DATE = re.compile(r"(\d{1,4})[-./](\d{1,2})[-./](\d{1,4})(?:[ T,]+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?\s*([AaPp][Mm])?)?")


def moment(x: str, month_first: bool) -> datetime | None:
    m = _DATE.search(x)
    if not m:
        return None
    a, b, c = (int(m[k]) for k in (1, 2, 3))
    y, mo, d = (a, b, c) if a > 31 else (c, a, b) if month_first else (c, b, a)
    h = int(m[4] or 0) % 12 + 12 * (m[7].lower() == "pm") if m[7] else int(m[4] or 0)
    try:
        return datetime(y + 2000 if y < 100 else y, mo, d, h, int(m[5] or 0), int(m[6] or 0))
    except ValueError:
        return None


def _find(head: list[str], *words: str) -> int | None:
    """First column whose title holds one of the words, tried in order."""
    low = [h.lower() for h in head]
    return next((k for w in words for k, h in enumerate(low) if w in h), None)


def _side(x: str) -> int:
    x = x.lower()
    return 1 if re.search(r"long|buy|achat|acheteu", x) else -1 if re.search(r"short|sell|vente|vendeu|court", x) else 0


def _tradingview(rows, k, months):
    head = rows[k]
    num, kind, when, price, sign = _find(head, "trade #", "trade no", "trade num", "n° ", "transaction", "trade"), _find(head, "type"), _find(head, "date"), _find(head, "price",
        "prix"), _find(head, "signal")
    out: dict[str, dict] = {}
    for r in rows[k + 1:]:
        if len(r) <= max(num, kind, when, price):
            continue
        t, leaving, at = out.setdefault(r[num], {}), re.search(r"exit|sortie", r[kind].lower()), moment(r[when], months)
        if at is None or np.isnan(amount(r[price])):  # a trade still open has no exit
            continue
        t.update({"exit_time": at, "exit": amount(r[price]), "note": r[sign] if sign is not None else ""} if leaving else {"entry_time": at, "entry": amount(r[price])})
        t["side"] = _side(r[kind]) or t.get("side", 0)
    return list(out.values())


def _metatrader(rows, k, months):
    head = rows[k]
    when, kind, way, price, note = (_find(head, *w) for w in (("time", "heure", "temps", "date"), ("type",), ("direction", "entry"), ("price", "prix"), ("comment",)))
    out, live = [], []
    for r in rows[k + 1:]:
        if len(r) <= max(when, kind, way, price) or not _side(r[kind]):
            continue
        at, px, side, move = moment(r[when], months), amount(r[price]), _side(r[kind]), r[way].lower()
        if at is None:
            continue
        if "out" in move and live:
            t = live.pop(0)
            out.append({**t, "exit_time": at, "exit": px, "note": r[note] if note is not None and len(r) > note else ""})
        if "in" in move.replace("/", " ").split():
            live.append({"entry_time": at, "entry": px, "side": side})
    return out


def _ninja(rows, k, months):
    head = rows[k]
    side, a, b, x, y, note = (_find(head, *w) for w in (("market pos",), ("entry time",), ("exit time",), ("entry price",), ("exit price",), ("exit name",)))
    return [{"entry_time": moment(r[a], months), "exit_time": moment(r[b], months), "side": _side(r[side]), "entry": amount(r[x]), "exit": amount(r[y]), "note": r[note] if note is not None else ""}
            for r in rows[k + 1:] if len(r) > max(side, a, b, x, y)]


READERS = {"tradingview": ("TradingView", _tradingview, lambda h: _find(h, "type") is not None and _find(h, "date") is not None and _find(h, "price", "prix") is not None and _find(h, "trade",
    "transaction") is not None),
           "metatrader5": ("MetaTrader 5", _metatrader, lambda h: _find(h, "deal", "transaction") is not None and _find(h, "direction") is not None and _find(h, "price", "prix") is not None),
           "ninjatrader": ("NinjaTrader", _ninja, lambda h: all(_find(h, w) is not None for w in ("market pos", "entry time", "exit time", "entry price", "exit price")))}


def read(raw: bytes) -> tuple[str, list[list[dict]]]:
    """(platform, possible readings). Two readings when day and month cannot be told apart."""
    rows = _rows(raw)
    for name in ("ninjatrader", "metatrader5", "tradingview"):
        _, reader, fits = READERS[name]
        k = next((k for k, r in enumerate(rows) if fits(r)), None)
        if k is None:
            continue
        stamps = [m for r in rows[k + 1:] for x in r if (m := _DATE.fullmatch(x)) and int(m[1]) <= 31]
        orders = [False] if any(int(m[1]) > 12 for m in stamps) or not stamps else [True] if any(int(m[2]) > 12 for m in stamps) else [False, True]
        found = [sorted((t for t in reader(rows, k, o) if t.get("side") and t.get("entry_time") and t.get("exit_time")), key=lambda t: t["entry_time"]) for o in orders]
        if any(found):
            return name, found
    raise ValueError("Liste de trades non reconnue. Exporte la liste des trades de TradingView, le rapport de MetaTrader 5 ou l'onglet Trades de NinjaTrader, en CSV.")


# ---------------------------------------------------------------- comparison

def _pairs(a, b, shift, tol):
    """Each of our trades with the closest one of the platform, same side, less than `tol` away. One to one."""
    links = sorted((abs(x["entry_time"] + shift - y["entry_time"]), i, j) for i, x in enumerate(a) for j in _near(b, x["entry_time"] + shift, tol) if (y := b[j])["side"] == x["side"])
    left, right = {}, set()
    for _, i, j in links:
        if i not in left and j not in right:
            left[i] = j
            right.add(j)
    return left


def _near(b, at, tol):
    import bisect
    k = bisect.bisect_left(b, at - tol, key=lambda t: t["entry_time"])
    while k < len(b) and b[k]["entry_time"] <= at + tol:
        yield k
        k += 1


def _clock(a, b, tol):
    """Difference between the clock of the platform and UTC, by steps of 15 minutes: the one that pairs the most trades, then with the closest prices."""
    def score(m):
        s = timedelta(minutes=m)
        p = _pairs(a, b, s, tol)
        far = [abs(b[j]["entry"] / a[i]["entry"] - 1) for i, j in p.items()]
        late = [abs((b[j]["entry_time"] - a[i]["entry_time"] - s).total_seconds()) for i, j in p.items()]
        return len(p), -round(float(np.median(far)), 7) if far else 0, -float(np.median(late)) if late else 0, -abs(m)
    return max(range(-14 * 60, 14 * 60 + 1, 15), key=score)


CAUSES = {
    "clock": "Décalage d'une heure : l'heure d'été n'est pas la même des deux côtés.",
    "session": "La plateforme ne traite jamais à cette heure : heures de séance différentes.",
    "chain": "Suite d'un écart précédent : l'autre côté était encore en position.",
    "feed": "Prix différents : flux de données ou contrat différent.",
    "exit": "Même entrée, autre sortie : stop et objectif dans la même bougie, ou prix un peu différents.",
    "data": "Signal présent d'un seul côté : données différentes, ou début de l'historique différent.",
    "rounding": "Écart de l'ordre de l'arrondi des prix.",
}


def compare(a: list[dict], raw: bytes, minutes: int, costs: Costs = Costs()) -> dict:
    """a: our trades, see ours(). Every trade of both lists is given back: matched, missing on the platform, or extra on the platform."""
    name, readings = read(raw)
    if not a:
        raise ValueError("Le terminal n'a aucun trade sur cette série. Choisis une série plus longue.")
    bar = timedelta(minutes=minutes)
    tol = bar - timedelta(seconds=1) if minutes < 1440 else bar
    best = None
    for b in readings:
        if b:
            m = _clock(a[-600:], b[-600:], tol)
            got = _pairs(a, b, timedelta(minutes=m), tol)
            if best is None or len(got) > len(best[2]):
                best = b, m, got
    b, m, link = best
    shift = timedelta(minutes=m)
    # Trades that only one summer time explains.
    hour = {}
    for i, x in enumerate(a):
        if i not in link and minutes <= 60:
            for d in (-60, 60):
                j = next((j for j in _near(b, x["entry_time"] + shift + timedelta(minutes=d), timedelta(seconds=59)) if j not in link.values() and j not in hour.values() and b[j]["side"] == x["side"]
                          and abs(b[j]["entry"] / x["entry"] - 1) < 0.002), None)
                if j is not None:
                    hour[i] = j
                    break
    link = {**link, **hour}
    start, end = max(a[0]["entry_time"] + shift, b[0]["entry_time"]) - bar, min(a[-1]["entry_time"] + shift, b[-1]["entry_time"]) + bar
    step = _step(b)
    open_hours = {t["entry_time"].hour for t in b}
    known = len(b) >= 60
    rows, back = [], {j: i for i, j in link.items()}
    events = sorted([(x["entry_time"] + shift, 0, i) for i, x in enumerate(a)] + [(y["entry_time"], 1, j) for j, y in enumerate(b) if j not in back])
    busy = [None, None]  # end of the last trade of each side
    outside = 0
    for at, which, k in events:
        x, y = (a[k], b[link[k]] if k in link else None) if which == 0 else (None, b[k])
        if not (start <= at <= end) and (x is None or y is None):
            outside += 1
            continue
        row = {"state": "matched" if x and y else "missing" if x else "extra", "side": (x or y)["side"], "ours": x and _show(x), "platform": y and _show(y)}
        if x and y:
            row["entry_gap"], row["exit_gap"] = y["entry"] - x["entry"], y["exit"] - x["exit"]
            row["same_exit"] = abs(x["exit_time"] + shift - y["exit_time"]) <= (tol if k not in hour else tol + timedelta(hours=1))
            small = max(step, x["entry"] * 1e-6)
            far = max(abs(row["entry_gap"]), abs(row["exit_gap"]) if row["same_exit"] else 0)
            row["cause"] = "clock" if k in hour else "exit" if not row["same_exit"] else None if far <= 1e-9 * x["entry"] else "rounding" if far <= small else "feed"
        else:
            other = busy[1 if x else 0]
            row["cause"] = "session" if x and known and at.hour not in open_hours else "chain" if other and other > at - bar else "data"
        if x:
            busy[0] = x["exit_time"] + shift
        if y:
            busy[1] = y["exit_time"]
        rows.append(row)
    n = Counter(r["state"] for r in rows)
    causes = Counter(r["cause"] for r in rows if r["cause"])
    both = [r for r in rows if r["state"] == "matched"]
    exits = [r for r in both if r["same_exit"]]
    gaps = [1e4 * r["entry_gap"] / r["ours"]["entry"] for r in both]
    seen = n["matched"] + n["missing"]
    out = {"platform": READERS[name][0], "ours": len(a), "theirs": len(b), "outside": outside, "clock_minutes": m, "matched": n["matched"], "missing": n["missing"], "extra": n["extra"],
        "same_exit": len(exits),
           "share": n["matched"] / max(1, n["matched"] + n["missing"] + n["extra"]), "median_entry_gap_bps": float(np.median(gaps)) if gaps else None, "worst_entry_gap_bps": float(max(gaps,
               key=abs)) if gaps else None,
           "causes": [{"id": k, "count": c, "text": CAUSES[k]} for k, c in causes.most_common()], "rows": rows}
    said = [f"{n['matched']} trades retrouvés sur {seen}, dont {len(exits)} avec la même sortie. {n['extra']} trades n'existent que sur la plateforme."]
    said += [f"Horloge de la plateforme : UTC {'+' if m >= 0 else '-'}{abs(m) // 60} h{f' {abs(m) % 60:02d}' if m % 60 else ''}, trouvée en alignant les trades."]
    said += [f"{outside} trades hors de la période commune ne sont pas comptés."] if outside else []
    said += [f"Seulement {len(rows)} trades à comparer : c'est trop peu pour conclure."] if len(rows) < FEW else []
    said += ["Moins de la moitié des trades correspondent. Vérifie le marché, l'unité de temps et la période avant tout."] if out["share"] < 0.5 else []
    return {**out, "summary": said}


def _step(b) -> float:
    """Smallest digit used by the prices of the platform."""
    digits = max((len(repr(float(t["entry"])).partition(".")[2].rstrip("0")) for t in b[:200]), default=2)
    return 10.0 ** -min(digits, 10)


def _show(t) -> dict:
    return {"entry_time": t["entry_time"].isoformat(), "exit_time": t["exit_time"].isoformat(), "entry": t["entry"], "exit": t["exit"], "reason": t.get("reason") or t.get("note") or ""}
