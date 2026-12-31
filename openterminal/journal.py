"""Trade journal: reads the history exported by a broker or a prop firm, then says what it holds. Everything stays on this computer.

Reading
- A file is only text here: HTML is cut into cells without being shown, a formula is never computed, no link is followed.
- What cannot be known is asked, never guessed: 03/04 is a day or a month, 1,234 is a thousand or one and a bit, a time without its zone.
- Each line that is not read is given back with its reason.
- Executions become trades first in, first out. A trade goes from flat to flat (`position`), or is one per closed lot (`fifo`). Both have the same total.

`gross` = result before costs, `fees` = commissions, taxes and swap (positive = paid), `net` = gross - fees.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import threading
import unicodedata
import uuid
import zipfile
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from html.parser import HTMLParser
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data, prop, robust
from .engine import Result

MAX_BYTES = 50_000_000
MAX_ROWS = 200_000
MIN_GROUP = 30   # below this, the average of a group says almost nothing

# ---------------------------------------------------------------- from bytes to rows


class _Cells(HTMLParser):
    """The rows of every table. Hidden cells, scripts and styles are skipped, a cell on 3 columns takes 3 places."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.row, self.cell, self.span, self.mute = [], None, None, 1, 0

    def _end_cell(self):
        if self.cell is not None and self.row is not None:
            self.row += [" ".join("".join(self.cell).split()), *[""] * (self.span - 1)]
        self.cell = None

    def _end_row(self):
        self._end_cell()
        if self.row:
            self.rows.append((self.getpos()[0], self.row))
            if len(self.rows) > MAX_ROWS:
                raise ValueError(f"Ce fichier dépasse {MAX_ROWS} lignes. Exporte une période plus courte.")
        self.row = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.mute += 1
        elif tag == "tr":
            self._end_row()
            self.row = []
        elif tag in ("td", "th"):
            self._end_cell()
            a = dict(attrs)
            if "hidden" not in (a.get("class") or "") and self.row is not None:
                self.cell, self.span = [], min(50, max(1, int(a["colspan"]))) if (a.get("colspan") or "").isdigit() else 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.mute = max(0, self.mute - 1)
        elif tag in ("td", "th"):
            self._end_cell()
        elif tag in ("tr", "table"):
            self._end_row()

    def handle_data(self, text):
        if self.cell is not None and not self.mute:
            self.cell.append(text)


def _html(text: str) -> list[tuple[int, list[str]]]:
    p = _Cells()
    p.feed(text)
    p._end_row()
    return p.rows


def _xlsx(raw: bytes) -> list[tuple[int, list[str]]]:
    """Values of the first sheets, as written. A formula gives the value stored next to it."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def xml(z, name):
        body = z.read(name)
        if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
            raise ValueError("Ce classeur contient des éléments interdits. Exporte-le en CSV.")
        return ElementTree.fromstring(body)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(i.file_size for i in z.infolist()) > 4 * MAX_BYTES:
                raise ValueError("Ce classeur est trop lourd. Exporte-le en CSV.")
            names = set(z.namelist())
            words = ["".join(t.text or "" for t in si.iter(f"{ns}t")) for si in xml(z, "xl/sharedStrings.xml")] if "xl/sharedStrings.xml" in names else []
            rows = []
            for sheet in sorted(n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[:10]:
                for r in xml(z, sheet).iter(f"{ns}row"):
                    row: list[str] = []
                    for c in r.iter(f"{ns}c"):
                        letters = re.match(r"[A-Z]{1,3}", c.get("r") or "")
                        at = sum((ord(x) - 64) * 26**i for i, x in enumerate(reversed(letters[0]))) - 1 if letters else len(row)
                        v = c.find(f"{ns}v")
                        text = "".join(t.text or "" for t in c.iter(f"{ns}t")) if c.get("t") == "inlineStr" else (v.text or "" if v is not None else "")
                        row += [""] * (min(at, 200) - len(row))
                        row.append(words[int(text)] if c.get("t") == "s" and text.isdigit() and int(text) < len(words) else text)
                    if row:
                        rows.append((int(r.get("r") or len(rows) + 1), [" ".join(x.split()) for x in row]))
                    if len(rows) > MAX_ROWS:
                        raise ValueError(f"Ce fichier dépasse {MAX_ROWS} lignes. Exporte une période plus courte.")
            return rows
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError):
        raise ValueError("Ce classeur est illisible. Exporte-le en CSV.") from None


def _decode(raw: bytes) -> tuple[str, str]:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        tries = ("utf-16",)
    elif raw[:400].count(b"\0") > len(raw[:400]) // 4:
        tries = ("utf-16-le",)
    else:
        tries = ("utf-8-sig", "cp1252", "latin-1")
    for enc in tries:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("Ce fichier est illisible. Exporte-le en CSV.")


def _csv(text: str, sep: str) -> list[tuple[int, list[str]]]:
    out, reader = [], csv.reader(io.StringIO(text, newline=""), delimiter=sep)
    try:
        for row in reader:
            if any(x.strip() for x in row):
                out.append((reader.line_num, [" ".join(x.split()) for x in row[:200]]))
            if len(out) > MAX_ROWS:
                raise ValueError(f"Ce fichier dépasse {MAX_ROWS} lignes. Exporte une période plus courte.")
    except csv.Error:
        return []
    return out


# ---------------------------------------------------------------- columns

MONEY = r"usdt|usdc|usd|eur|gbp|chf|jpy|cad|aud"
ZONES = {"utc": "UTC", "gmt": "UTC", "cst": "America/Chicago", "cdt": "America/Chicago", "ct": "America/Chicago", "est": "America/New_York", "edt": "America/New_York", "et": "America/New_York",
         "cet": "Europe/Paris", "cest": "Europe/Paris"}


def plain(text: str) -> str:
    """Header in simple letters: accents, punctuation and currency removed."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().replace("%", " pct ")
    t = re.sub(r"\((?:utc|gmt)[^)]*\)|\((?:cst|cdt|ct|est|edt|et|cet|cest)\)", " ", t)
    return re.sub(rf"\s+(?:{MONEY})$", "", re.sub(r"[^a-z0-9]+", " ", t).strip())


def zone_of(header: str) -> str | None:
    """A zone written in the title of the column."""
    m = re.search(r"\(\s*(utc|gmt)\s*(?:([+-])\s*(\d{1,2})(?::?(\d{2}))?)?\s*\)|\(\s*(cst|cdt|ct|est|edt|et|cet|cest)\s*\)", header.lower())
    if not m:
        return None
    if m[5]:
        return ZONES[m[5]]
    return f"{m[2]}{int(m[3]):02d}:{m[4] or '00'}" if m[3] and int(m[3] + (m[4] or "00")) else "UTC"


TRADE = ("symbol", "side", "size", "entry_time", "exit_time", "entry", "exit", "pnl", "fees", "fees2", "swap", "currency", "id")
FILL = ("symbol", "side", "size", "time", "price", "pnl", "fees", "fees2", "swap", "fee_unit", "multiplier", "currency", "status", "id")
LEGS = ("symbol", "size", "buy_time", "sell_time", "buy", "sell", "pnl", "fees", "currency", "id", "id2")
PAIRS = ("symbol", "id", "side", "time", "price", "size", "pnl", "fees")
KINDS = {"trades": TRADE, "fills": FILL, "legs": LEGS, "pairs": PAIRS}
NEEDED = {"trades": ("symbol", "side", "size", "exit_time", "entry", "exit"), "fills": ("symbol", "side", "size", "time", "price"),
          "legs": ("symbol", "size", "buy_time", "sell_time", "buy", "sell"), "pairs": ("id", "side", "time", "price", "size")}
TIMES = ("entry_time", "exit_time", "time", "buy_time", "sell_time")
NUMBERS = ("size", "entry", "exit", "price", "buy", "sell", "pnl", "fees", "fees2", "swap", "multiplier")
FIELD_NAMES = {"symbol": "Marché", "side": "Sens", "size": "Quantité", "entry_time": "Date d'entrée", "exit_time": "Date de sortie", "entry": "Prix d'entrée", "exit": "Prix de sortie",
               "pnl": "Résultat", "fees": "Frais", "fees2": "Autres frais", "swap": "Swap", "currency": "Devise", "id": "Numéro", "id2": "Second numéro",
               "time": "Date", "price": "Prix", "fee_unit": "Devise des frais",
               "multiplier": "Valeur du point", "status": "État", "buy_time": "Date d'achat", "sell_time": "Date de vente", "buy": "Prix d'achat", "sell": "Prix de vente"}

# Titles seen in exports, the most precise first. "price#2": the second column with that title.
WORDS = {
    "symbol": "symbol|symbole|instrument|item|contractname|contract name|contract|contrat|pair|paire|ticker|market|marche|product|produit|asset",
    "side": "side|sens|direction|opening direction|market pos|market position|position side|buy sell|b s|action|type|trade type",
    "size": "size|taille|quantity|quantite|qty|volume|volumes|lots|lot|contracts|contrats|amount|closing quantity|filled qty|filledqty|qty filled|executed|exec qty|montant",
    "entry_time": "entry time|entry date|open time|opening time|open date|enteredat|entered at|date d entree|heure d entree|date entree|date d ouverture|heure d ouverture|"
                  "ouverture|time#1|heure#1",
    "exit_time": "exit time|exit date|close time|closing time|close date|exitedat|exited at|closed at|date de sortie|heure de sortie|date sortie|"
                 "date de cloture|heure de cloture|cloture|time#2|heure#2",
    "entry": "entry price|entryprice|open price|opening price|avg entry price|average entry price|prix d entree|prix entree|prix d ouverture|price#1|prix#1|entry",
    "exit": "exit price|exitprice|close price|closing price|avg exit price|average exit price|prix de sortie|prix sortie|prix de cloture|price#2|prix#2|exit",
    "pnl": "net profit|net p l|net pnl|realized p l|realized pnl|realized profit|closed p l|closed pnl|pnl|p l|profit|profit loss|profits|resultat|resultat net|gain|benefice|net",
    "fees": "commission|commissions|fees|fee|frais|comm fee|comm|ibcommission|trading fee",
    "fees2": "taxes|tax|clearing fee|exchange fee|autres frais", "swap": "swap|swaps|echange|funding|rollover|financement",
    "currency": "currency|devise|currencyprimary|quote asset", "id": "id|ticket|trade number|trade id|tradeid|order id|order number|position|deal|numero|trade|execid|exec id",
    "time": "fill time|filled time|execution time|exec time|date time|datetime|date and time|time|"
            "date|timestamp|update time|trade time|transaction time|heure|date heure|date et heure",
    "price": "fill price|filled price|avg fill price|avgprice|avg price|average price|exec price|t price|tradeprice|trade price|price|prix|prix d execution",
    "fee_unit": "fee coin|fee currency|commission asset|feecoin|commission currency", "multiplier": "multiplier|multiplicateur|point value|valeur du point", "status": "status|statut|etat|state",
}


@dataclass(frozen=True)
class Format:
    id: str
    label: str
    kind: str
    need: str                      # titles that must all be there, "a/b" = one or the other
    map: dict = field(default_factory=dict)
    net: bool | None = None        # is the result after costs? None: not sure, checked against the prices or asked
    spot: bool = False             # what was not bought cannot be sold
    invert: bool = False           # the side written is the one of the closing order
    hint: dict = field(default_factory=dict)  # what this broker usually does, offered next to the question


FORMATS = [
    Format("mt4", "MetaTrader 4", "trades", "ticket|open time|type|size|item|close time|profit", {"id": "ticket", "symbol": "item", "side": "type"}, False, hint={"tz": "mt"}),
    Format("mt5", "MetaTrader 5, positions", "trades", "position|symbol/symbole|type|volume|profit|time#2/heure#2|price#2/prix#2", {"id": "position", "side": "type"}, False, hint={"tz": "mt"}),
    Format("mt5_deals", "MetaTrader 5, transactions", "fills", "deal/transaction|symbol/symbole|type|direction|volume|price/prix|profit",
           {"id": "deal|transaction", "side": "type", "fees2": "fee|frais", "fees": "commission"}, False, hint={"tz": "mt"}),
    Format("tradovate", "Tradovate, performance", "legs", "symbol|qty|buyprice|sellprice|boughttimestamp|soldtimestamp|pnl",
           {"buy": "buyprice", "sell": "sellprice", "buy_time": "boughttimestamp", "sell_time": "soldtimestamp", "id": "buyfillid", "id2": "sellfillid"}, False, hint={"date": "mdy"}),
    Format("tradovate_orders", "Tradovate, ordres", "fills", "b s|contract|filledqty/filled qty|avgprice/avg fill price|fill time",
           {"size": "filledqty|filled qty", "price": "avgprice|avg fill price", "id": "orderid|order id"}, hint={"date": "mdy"}),
    Format("ninjatrader", "NinjaTrader, trades", "trades", "instrument|market pos|entry price|exit price|entry time|exit time|profit", {"id": "trade number"}),
    Format("ninjatrader_fills", "NinjaTrader, exécutions", "fills", "instrument|action|quantity|price|time|e x", {}),
    Format("projectx", "TopstepX et ProjectX", "trades", "contractname|enteredat|exitedat|entryprice|exitprice|pnl", {"fees2": "commissions", "fees": "fees", "side": "type"}, hint={"date": "mdy"}),
    Format("rithmic", "Rithmic R|Trader", "fills", "buy sell|symbol|qty filled|avg fill price", {"time": "fill time|update time|create time"}, hint={"date": "mdy"}),
    Format("ctrader", "cTrader", "trades", "symbol|opening direction|closing time|entry price|closing price",
           {"size": "closing quantity|closing volume|quantity|volume", "pnl": "net|net profit"}, True, hint={"date": "dmy"}),
    Format("ib", "Interactive Brokers, relevé", "fills", "datadiscriminator|symbol|date time|quantity|t price",
           {"side": "", "fees": "comm fee|comm in", "pnl": "realized p l", "status": "datadiscriminator", "id": ""}, True),
    Format("ib_flex", "Interactive Brokers, Flex", "fills", "symbol|quantity|tradeprice|datetime/date time/tradedate", {"pnl": "fifopnlrealized", "time": "datetime|date time|tradedate"}, True),
    Format("tradingview", "TradingView, liste des trades", "pairs", "trade|type|signal|date time/date and time|contracts/position size qty/quantity/qty",
           {"id": "trade", "side": "type", "time": "date time|date and time", "size": "contracts|position size qty|quantity|qty", "pnl": "net p l|profit", "price": "price"}, True),
    Format("tradingview_orders", "TradingView, ordres simulés", "fills", "symbol|side|fill price|status", {"time": "closing time|update time|time|placing time", "size": "filled qty|qty"}, None),
    Format("binance_futures", "Binance Futures", "fills", "symbol|side|price|quantity|realized profit", {}, False),
    Format("binance_spot", "Binance Spot", "fills", "pair|side|price|executed|fee", {"size": "executed"}, spot=True),
    Format("bybit", "Bybit, positions fermées", "trades", "entry price|exit price|closed p l|closing direction/side",
           {"symbol": "contracts|symbol|market", "side": "closing direction|side", "size": "qty|closed size|quantity",
           "exit_time": "filled settlement time|trade time|filled time|closing time|create time", "entry_time": ""}, True, invert=True),
]
KNOWN = {f.id: f for f in FORMATS}


def _find(titles: list[str], words: str) -> int | None:
    for w in words.split("|"):
        name, _, nth = w.partition("#")
        hits = [i for i, t in enumerate(titles) if t == name]
        if name and len(hits) >= int(nth or 1):
            return hits[int(nth or 1) - 1]
    return None


def _match(titles: list[str]) -> Format | None:
    return next((f for f in FORMATS if all(any(_find(titles, w) is not None for w in need.split("/")) for need in f.need.split("|"))), None)


def _columns(titles: list[str], kind: str, fmt: Format | None) -> dict[str, int]:
    out: dict[str, int] = {}
    own = fmt.map if fmt else {}
    for f in KINDS[kind]:
        i = _find(titles, own[f] if f in own else WORDS.get(f, ""))
        if i is not None and (i not in out.values() or f in own):
            out[f] = i
    return out


def _kind(titles: list[str]) -> str | None:
    a, b = _columns(titles, "trades", None), _columns(titles, "fills", None)
    if {"exit", "entry", "exit_time"} <= set(a) and len({a["entry"], a["exit"]}) == 2:
        return "trades"
    return "fills" if {"price", "time", "size"} <= set(b) and len({b["price"], b["time"], b["size"]}) == 3 else None


@dataclass
class Table:
    title: str
    header: list[str]
    rows: list[tuple[int, list[str]]]
    format: Format | None
    kind: str | None


def _tables(rows: list[tuple[int, list[str]]]) -> list[Table]:
    out, title, inside = [], "", False
    for line, row in rows:
        words = [c for c in row if c]
        if len(words) >= 3 and not any(c[0].isdigit() or c[0] in "+-(" and c[1:2].isdigit() for c in words):
            titles = [plain(c) for c in row]
            fmt = _match(titles)
            kind = fmt.kind if fmt else _kind(titles)
            if kind:
                same = next((i for i, x in enumerate(out) if [plain(c) for c in x.header] == titles), None)  # the same titles again, on the next page or for the next kind of product
                out.append(out.pop(same) if same is not None else Table(title, row, [], fmt, kind))
                inside = True
                continue
            if inside and sum(t in {plain(c) for c in out[-1].header} for t in titles if t) >= max(3, 0.6 * len(words)):
                inside = False  # another section, with nearly the same titles: open positions, pending orders
        if len(words) == 1:
            title = words[0][:80]
        if inside:
            out[-1].rows.append((line, row))
    return out


def _rank(t: Table) -> tuple:
    return (bool(t.rows), -FORMATS.index(t.format) if t.format else -99, len(t.rows))


# ---------------------------------------------------------------- numbers and dates

_NUM = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")


def _bare(text: str) -> tuple[str, bool, str]:
    """Digits and separators, is it negative, letters that follow (a currency or a coin)."""
    t = text.replace("−", "-").replace("–", "-").replace("\u00a0", " ").replace("\u202f", " ").strip()
    t = re.sub(rf"(?i)[$€£¥]|^(?:{MONEY})\s", "", t).strip()
    neg = t.startswith("(") and t.endswith(")")
    m = re.match(r"^([-+]?)\s*([\d.,'’ ]+(?:[eE][-+]?\d+)?)\s*(-?)\s*%?\s*([A-Za-z]{0,12})$", t.strip("()").strip())
    if not m or t[:1] in "=@":
        return "", False, ""
    return re.sub(r"[ '’]", "", m[2]), neg or m[1] == "-" or m[3] == "-", m[4].upper()


def decimal_of(text: str) -> str:
    """What one number proves about the decimal sign: "." "," "?" (could be both) or "" (nothing)."""
    t = _bare(text)[0]
    dots, commas = t.count("."), t.count(",")
    if dots and commas:
        return "." if t.rfind(".") > t.rfind(",") else ","
    if not dots and not commas:
        return ""
    s, other = (".", ",") if dots else (",", ".")
    if dots + commas > 1:
        return other
    a, b = t.split(s)
    return "?" if len(b) == 3 and 1 <= len(a) <= 3 and a.strip("0") else s


def number(text: str, dec: str = ".") -> float | None:
    t, neg, _ = _bare(text)
    if not t:
        return None
    group = "," if dec == "." else "."
    if group in t:
        whole, _, rest = t.partition(dec)
        if group in rest or not re.fullmatch(rf"\d{{1,3}}(?:{re.escape(group)}\d{{3}})+", whole):
            return None
        t = t.replace(group, "")
    t = t.replace(dec, ".")
    if not _NUM.match(t):
        return None
    v = float(t)
    return (-v if neg else v) if math.isfinite(v) else None


MONTHS = {m: i % 12 + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec janv fevr mars avr mai juin juil aout sept oct nov dec".split())}
_CLOCK = r"(?:[\sT,;]+(\d{1,2}):?(\d{2})(?::?(\d{2}))?(?:[.,](\d{1,6})\d*)?\s*([AaPp])?\.?[Mm]?\.?\s*(Z|UTC|GMT|[+-]\d{2}:?\d{2})?)?\s*$"
_YMD = re.compile(r"^(\d{4})([./-]?)(\d{1,2})\2(\d{1,2})" + _CLOCK)
_NUMERIC = re.compile(r"^(\d{1,2})([./-])(\d{1,2})\2(\d{4}|\d{2})" + _CLOCK)
_WORDY = re.compile(r"^(?:(\d{1,2})[\s-]+([a-z]{3,9})\.?|([a-z]{3,9})\.?\s+(\d{1,2}))[\s,-]+(\d{4})" + _CLOCK, re.I)


def date_order_of(text: str) -> str:
    """What one date proves: "dmy", "mdy", "?" (both possible) or "" (nothing to choose)."""
    m = _NUMERIC.match(text.strip())
    if not m or m[1].lstrip("0") == m[3].lstrip("0"):
        return ""
    a, b = int(m[1]), int(m[3])
    return "?" if a <= 12 and b <= 12 else "dmy" if a > 12 >= b else "mdy" if b > 12 >= a else ""


def when(text: str, order: str = "ymd") -> tuple[datetime, bool] | None:
    """The date, and whether its zone was written with it."""
    t = text.strip()
    if re.fullmatch(r"\d{10}|\d{13}", t):
        return datetime.fromtimestamp(int(t[:10]), UTC) + timedelta(milliseconds=int(t[10:] or 0)), True
    if re.fullmatch(r"[2-6]\d{4}(?:\.\d+)?", t):  # a date as a spreadsheet stores it
        return datetime(1899, 12, 30) + timedelta(seconds=round(float(t) * 86400)), False
    if m := _YMD.match(t):
        y, mo, d, rest = int(m[1]), int(m[3]), int(m[4]), m.groups()[4:]
    elif m := _NUMERIC.match(t):
        a, b, y = int(m[1]), int(m[3]), int(m[4])
        d, mo = (a, b) if order == "dmy" else (b, a)
        y, rest = y + 2000 if y < 100 else y, m.groups()[4:]
    elif m := _WORDY.match(unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()):
        name = (m[2] or m[3]).lower()
        mo = MONTHS.get(name) or MONTHS.get(name[:4]) or MONTHS.get(name[:3])
        d, y, rest = int(m[1] or m[4]), int(m[5]), m.groups()[5:]
        if not mo:
            return None
    else:
        return None
    h, mi, s, us, half, zone = rest
    h = int(h or 0)
    if half:
        h = h % 12 + (12 if half.lower() == "p" else 0)
    try:
        at = datetime(y, mo, d, h, int(mi or 0), int(s or 0), int((us or "0").ljust(6, "0")))
    except ValueError:
        return None
    if not 1980 <= y <= 2100:
        return None
    if zone:
        off = timedelta() if zone in ("Z", "UTC", "GMT") else (1 if zone[0] == "+" else -1) * timedelta(hours=int(zone[1:3]), minutes=int(zone[-2:]))
        return at.replace(tzinfo=timezone(off)).astimezone(UTC), True
    return at, False


def to_utc(at: datetime, zone: str) -> datetime:
    if at.tzinfo:
        return at.astimezone(UTC)
    if zone == "mt":  # most MetaTrader servers close their day at 5 pm in New York: seven hours ahead of it
        return (at - timedelta(hours=7)).replace(tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)
    if zone[:1] in "+-":
        return at.replace(tzinfo=timezone((1 if zone[0] == "+" else -1) * timedelta(hours=int(zone[1:3]), minutes=int(zone[4:6])))).astimezone(UTC)
    return at.replace(tzinfo=ZoneInfo(zone)).astimezone(UTC)


def _zone_ok(zone: str) -> str:
    try:
        to_utc(datetime(2024, 1, 1), zone)
    except (ValueError, KeyError, OSError, IndexError):
        raise ValueError("Ce fuseau horaire est inconnu. Choisis-en un dans la liste.") from None
    return zone


ZONE_CHOICES = [("mt", "Serveur MetaTrader (New York + 7 h)"), ("UTC", "UTC"), ("Europe/Paris", "Paris"), ("Europe/London", "Londres"), ("America/New_York", "New York"),
                ("America/Chicago", "Chicago"), ("+01:00", "UTC+1 toute l'année"), ("+02:00", "UTC+2 toute l'année"), ("+03:00", "UTC+3 toute l'année")]

# ---------------------------------------------------------------- from rows to trades

# Money for one point and one contract, from the public specifications of the exchanges. Grains are quoted in cents.
POINTS = {"NQ": 20, "MNQ": 2, "ES": 50, "MES": 5, "YM": 5, "MYM": 0.5, "RTY": 50, "M2K": 5,
          "CL": 1000, "MCL": 100, "QM": 500, "GC": 100, "MGC": 10, "SI": 5000, "SIL": 1000, "HG": 25000, "PL": 50,
          "NG": 10000, "6E": 125000, "M6E": 12500, "6B": 62500, "6J": 12500000, "6A": 100000, "6C": 100000, "6S": 125000,
          "ZN": 1000, "ZB": 1000, "UB": 1000, "ZF": 1000, "ZT": 2000, "ZC": 50, "ZS": 50,
          "ZW": 50, "NKD": 5, "FDAX": 25, "FDXM": 5, "FESX": 10, "MBT": 0.1}
FUTURE = re.compile(r"^(?:[A-Z]+\.)*([A-Z0-9]{1,4}?)(?:[ ._-]?([FGHJKMNQUVXZ]\d{1,2})| (?:\d{2}-\d{2}|[A-Z]{3}\d{2}))(?:[ .@_].*)?$|^([A-Z0-9]+?)\d!$")
PAIR = re.compile(r"^(?:EUR|USD|GBP|CHF|JPY|CAD|AUD|NZD|XAU|XAG)[./]?(?:EUR|USD|GBP|CHF|JPY|CAD|AUD|NZD)\b")
BUY = {"buy", "long", "b", "bot", "bought", "achat", "acheter", "achete", "buy to cover", "buytocover", "open long", "close short", "buy to open", "buy to close"}
SELL = {"sell", "short", "s", "sld", "sold", "vente", "vendre", "vendu", "sell short", "sellshort", "open short", "close long", "sell to open", "sell to close"}
CASH = {"balance", "credit", "deposit", "withdrawal", "solde", "depot", "retrait", "bonus", "correction", "dividend", "interest"}
DONE = {"filled", "complete", "completed", "partially filled", "partial", "partiallyfilled", "execute", "executed", "order", "trade", "rempli", "closed", "finished"}
REASONS = {"date": "La date n'est pas lisible.", "number": "Un nombre n'est pas lisible.", "side": "Le sens (achat ou vente) n'est pas lisible.", "symbol": "Le marché manque.",
           "price": "Le prix doit être positif.", "size": "La quantité doit être positive.", "order": "La sortie est avant l'entrée.", "twice": "Cette ligne est en double.",
           "half": "Il manque l'entrée ou la sortie de ce trade.",
           "sold": "Vente sans achat dans le fichier. Exporte une période plus longue."}


def safe(text: str) -> str:
    """Text that no screen and no spreadsheet can take for code."""
    t = "".join(c for c in text if c.isprintable()).replace("<", "‹").replace(">", "›")[:120]
    return "'" + t if t[:1] in ("=", "@") or t[:1] in "+-" and t[1:2] and not (t[1].isdigit() or t[1] in ".$€£ ") else t


def _symbol(text: str) -> str:
    return re.sub(r"[^\w .:/@#&^!=+-]", "", text).lstrip("=+@- ")[:40].strip()


def root(symbol: str) -> str | None:
    """NQ for NQH5, MNQZ24, "NQ 03-25", CME_MINI:NQ1! or CON.F.US.MNQ.H25. None when it is not written like a future."""
    m = FUTURE.match(symbol.upper().replace("/", "").split(":")[-1])
    return m[1] or m[3] if m else None


@dataclass
class Fill:
    line: int
    symbol: str
    side: int
    size: float
    price: float
    at: datetime
    fees: float = 0.0
    pnl: float | None = None
    currency: str = ""
    mult: float = 1.0


def rounds(fills: list[Fill], group: str = "position", spot: bool = False) -> tuple[list[dict], list[dict], list[Fill]]:
    """Executions to trades, first in first out. Returns the trades, what is still open, and the sales of something never bought.
    A reported result goes to the lots it closes, in proportion. An order that crosses zero closes one trade and opens the next."""
    if group not in ("position", "fifo"):
        raise ValueError("Choisis un trade par position, ou un trade par lot fermé.")
    out, still, orphans = [], [], []
    books: dict = defaultdict(list)
    for f in sorted(fills, key=lambda f: (f.at, f.line)):
        books[f.symbol, f.currency].append(f)
    for (symbol, currency), book in books.items():
        lots: deque = deque()  # [size left, fill]
        pieces: list[dict] = []
        way, peak = 0, 0.0

        def flush(pieces=pieces, symbol=symbol, currency=currency):
            if pieces:
                out.extend(_merge(pieces, symbol, currency) if group == "position" else [_merge([p], symbol, currency)[0] for p in pieces])
                pieces.clear()
        for f in book:
            left, held = f.size, sum(x[0] for x in lots)
            closing = min(left, held) if way == -f.side else 0.0
            while left > 1e-9 * f.size:
                if not lots or way == f.side:
                    if spot and f.side < 0:
                        orphans.append(f)
                        break
                    lots.append([left, f])
                    way, left = f.side, 0.0
                    peak = max(peak, sum(x[0] for x in lots))
                    break
                lot, first = lots[0]
                q = min(left, lot)
                gross = f.pnl * q / closing if f.pnl is not None else (f.price - first.price) * way * q * f.mult
                pieces.append({"side": way, "size": q, "entry": first.price, "exit": f.price, "in": first.at, "out": f.at, "gross": gross, "fees": first.fees * q / first.size + f.fees * q / f.size,
                               "mult": f.mult, "line": first.line})
                left -= q
                lots[0][0] -= q
                if lots[0][0] <= 1e-9 * first.size:
                    lots.popleft()
                if not lots or spot and sum(x[0] for x in lots) <= 0.01 * peak:  # dust left by fees paid in coins
                    flush()
                    lots.clear()
                    way, peak = 0, 0.0
        flush()
        if lots:
            q = sum(x[0] for x in lots)
            still.append({"symbol": symbol, "side": way, "size": q, "entry": sum(x[0] * x[1].price for x in lots) / q, "since": lots[0][1].at.isoformat()})
    return out, still, orphans


def _merge(p: list[dict], symbol: str, currency: str) -> list[dict]:
    q = sum(x["size"] for x in p)
    return [{"symbol": symbol, "currency": currency, "side": p[0]["side"], "size": q, "entry": sum(x["size"] * x["entry"] for x in p) / q, "exit": sum(x["size"] * x["exit"] for x in p) / q,
             "entry_time": min(x["in"] for x in p), "exit_time": max(x["out"] for x in p), "gross": sum(x["gross"] for x in p), "fees": sum(x["fees"] for x in p),
             "mult": p[0]["mult"], "line": p[0]["line"]}]


# ---------------------------------------------------------------- the steps of the screen

_drafts: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()


def upload(raw: bytes, filename: str) -> dict:
    """First step. The file stays in memory until the trades are saved, it is never written on disk."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Ce fichier dépasse 50 Mo. Exporte une période plus courte.")
    if not raw.strip():
        raise ValueError("Ce fichier est vide.")
    sep = enc = ""
    if raw[:2] == b"PK":
        kind, tables = "xlsx", _tables(_xlsx(raw))
    elif raw[:4] in (b"\xd0\xcf\x11\xe0", b"%PDF"):
        raise ValueError("Ce type de fichier n'est pas lu. Exporte l'historique en CSV, HTML ou XLSX.")
    else:
        text, enc = _decode(raw)
        if re.search(r"<\s*(?:html|table|tr)\b", text[:20_000], re.I):
            kind, tables = "html", _tables(_html(text))
        else:
            kind, tables, best = "csv", [], ()
            for s in ",;\t|":
                got = _tables(_csv(text, s))
                score = max(map(_rank, got), default=())
                if score > best:
                    tables, best, sep = got, score, s
            if not tables:  # unknown titles: the columns are shown and the user points at them
                sep = max(",;\t|", key=text[:5000].count)
                rows = _csv(text, sep)
                if len(rows) >= 2 and len(rows[0][1]) >= 4:
                    tables = [Table("", rows[0][1], rows[1:], None, None)]
    if not tables:
        raise ValueError("Aucun tableau de trades trouvé dans ce fichier. Exporte l'historique complet, avec les titres des colonnes.")
    did = uuid.uuid4().hex[:12]
    with _lock:
        _drafts[did] = {"file": safe(os.path.basename(filename or "fichier")), "type": kind, "separator": sep, "encoding": enc, "tables": tables, "best": tables.index(max(tables, key=_rank))}
        while len(_drafts) > 5:
            _drafts.popitem(last=False)
    return read(did, {})


def _draft(did: str) -> dict:
    if did not in _drafts:
        raise ValueError("Ce fichier n'est plus en mémoire. Importe-le de nouveau.")
    return _drafts[did]


def _ask(key: str, text: str, choices: list[tuple], hint=None) -> dict:
    return {"id": key, "text": text, "choices": [{"value": v, "label": label} for v, label in choices], "hint": hint}


def read(did: str, options: dict) -> dict:
    """The file under the choices made so far: columns, questions left, trades, refused lines, quality.
    `options`: table, kind, mapping {field: column}, date ("dmy" "mdy"), decimal ("." ","), tz, net (bool), group, points {symbol: value}, symbol."""
    return _read(_draft(did), options, did)[0]


def _read(d: dict, o: dict, did: str = "") -> tuple[dict, list[dict]]:
    at = o.get("table")
    at = d["best"] if at is None else int(at)
    if not 0 <= at < len(d["tables"]):
        raise ValueError("Ce tableau n'existe pas dans le fichier.")
    t = d["tables"][at]
    titles = [plain(c) for c in t.header]
    kind = o.get("kind") or t.kind or "trades"
    if kind not in KINDS:
        raise ValueError("Choisis des trades complets ou des exécutions.")
    fmt = t.format if t.format and t.format.kind == kind else None
    cols = _columns(titles, kind, fmt)
    for f, i in (o.get("mapping") or {}).items():
        if f not in KINDS[kind]:
            continue
        if i is None:
            cols.pop(f, None)
        elif 0 <= int(i) < len(t.header):
            cols[f] = int(i)
    lacks = [f for f in NEEDED[kind] if f not in cols and not (f == "side" and kind == "fills") and not (f == "symbol" and o.get("symbol"))]
    rows = [(line, r + [""] * (len(t.header) - len(r))) for line, r in t.rows]
    if t.format and t.format.id == "ib":
        rows = [x for x in rows if x[1][0] == t.header[0]]
    questions, warnings = [], []
    if lacks:
        questions.append(_ask("mapping", "Indique les colonnes : " + ", ".join(FIELD_NAMES[f].lower() for f in lacks) + ".", [], lacks))

    def cells(names):
        return [r[cols[f]] for _, r in rows for f in names if f in cols and r[cols[f]]]
    # The order of day and month: proved by one date above 12, or asked.
    proof = {date_order_of(c) for c in cells(TIMES)} - {""}
    order = o.get("date") or ("dmy" if proof <= {"dmy", "?"} and "dmy" in proof else "mdy" if proof <= {"mdy", "?"} and "mdy" in proof else None)
    if order not in (None, "dmy", "mdy"):
        raise ValueError("L'ordre de la date est jour puis mois, ou mois puis jour.")
    if order is None and proof:
        sample = next(c for c in cells(TIMES) if date_order_of(c) == "?") if "?" in proof else cells(TIMES)[0]
        questions.append(_ask("date", f"La date {safe(sample.split(' ')[0])} commence par le jour ou par le mois ?", [("dmy", "Le jour"), ("mdy", "Le mois")], fmt.hint.get("date") if fmt else None))
    marks = {decimal_of(c) for c in cells(NUMBERS)} - {""}
    sure = marks - {"?"}
    dec = o.get("decimal") or (sure.pop() if len(sure) == 1 else "." if not marks else None)
    if dec not in (None, ".", ","):
        raise ValueError("Le signe décimal est le point ou la virgule.")
    if dec is None:
        sample = next((c for c in cells(NUMBERS) if decimal_of(c) == "?"), cells(NUMBERS)[0])
        questions.append(_ask("decimal", f"Dans le nombre {safe(sample)}, quel signe sépare les décimales ?", [(".", "Le point"), (",", "La virgule")]))
    zones = {zone_of(t.header[cols[f]]) for f in TIMES if f in cols}
    written = [when(c, order or "dmy") for c in cells(TIMES)[:2000]]
    inside = bool(written) and all(x[1] for x in written if x) and any(written)
    zone = _zone_ok(o["tz"]) if o.get("tz") else zones.pop() if len(zones) == 1 and None not in zones else "UTC" if inside else None
    if zone is None and not lacks:
        questions.append(_ask("tz", "Dans quel fuseau horaire sont les heures de ce fichier ?", ZONE_CHOICES, fmt.hint.get("tz") if fmt else None))

    rejected, ignored, trades, still = [], Counter(), [], []
    net_is = o.get("net", fmt.net if fmt else None)
    blocked = {q["id"] for q in questions} & {"mapping", "date", "decimal"}
    unknown: dict[str, float] = {}
    if not blocked:
        trades, still = _build(t.header, rows, cols, kind, fmt, o, order or "dmy", dec, zone or "UTC", rejected, ignored, warnings, unknown)
    if unknown:
        for s in sorted(unknown):
            questions.append({**_ask("points", f"Combien vaut un point de {s} pour une quantité de 1 ?", [], POINTS.get(s)), "symbol": s})
    fees = any(x["fees"] for x in trades)
    has_pnl = "pnl" in cols and not blocked
    if has_pnl and net_is is None:
        net_is = _net_or_gross(trades) if fees else True
        if net_is is None:
            questions.append(_ask("net", "Le résultat du fichier compte-t-il déjà les frais ?", [(True, "Oui, frais déduits"), (False, "Non, avant frais")]))
            net_is = False
    if has_pnl and net_is:
        for x in trades:
            x["gross"] += x["fees"]
    if has_pnl and kind != "fills":
        _implied(trades)
    for x in trades:
        x["net"] = x["gross"] - x["fees"]
    fit = _coherence(trades) if has_pnl else None
    if fit is not None and fit < 0.8:
        warnings.append("Le résultat annoncé ne correspond pas aux prix sur une partie des trades. Vérifie les colonnes, le signe décimal et les frais.")
    if trades and not fees:
        warnings.append("Aucun frais dans ce fichier. Le résultat réel est plus bas si ton courtier en prélève.")
    if len({x["currency"] for x in trades}) > 1:
        warnings.append("Plusieurs devises dans ce fichier. Elles ne sont jamais additionnées, choisis-en une dans l'analyse.")
    if trades and any(x["entry_time"] is None for x in trades):
        warnings.append("La date d'entrée manque. La durée des trades reste inconnue.")
    if still:
        warnings.append("Des positions sont encore ouvertes à la fin du fichier. Elles ne sont pas comptées.")
    trades.sort(key=lambda x: (x["exit_time"], x["line"]))
    sheet = [_public(x) for x in trades]
    view = {
        "id": did, "file": d["file"], "type": d["type"], "separator": d["separator"], "encoding": d["encoding"], "table": at,
        "tables": [{"i": i, "title": safe(x.title), "rows": len(x.rows), "format": x.format.label if x.format else None} for i, x in enumerate(d["tables"])],
        "format": fmt.id if fmt else "generic", "format_label": fmt.label if fmt else "Colonnes reconnues une par une", "kind": kind,
        "columns": [{"i": i, "title": safe(c)} for i, c in enumerate(t.header)], "mapping": cols, "fields": [{"id": f, "label": FIELD_NAMES[f], "needed": f in NEEDED[kind]} for f in KINDS[kind]],
        "date": order, "decimal": dec, "tz": zone, "net": net_is if has_pnl else None, "group": o.get("group", "position"), "questions": questions, "warnings": warnings,
        "raw": [[safe(c) for c in r] for _, r in rows[:12]], "preview": sheet[:30], "rejected": rejected[:200], "rejected_count": len(rejected), "ignored": dict(ignored), "open": still[:50],
        "quality": _quality(len(rows) - sum(ignored.values()), rejected, trades, fit, fees, still), "ready": not questions and bool(trades),
        "summary": {"trades": len(trades), "net": sum(x["net"] for x in trades), "fees": sum(x["fees"] for x in trades), "symbols": sorted({x["symbol"] for x in trades})[:50],
                    "currencies": sorted({x["currency"] for x in trades}), "start": sheet[0]["exit_time"] if sheet else None, "end": sheet[-1]["exit_time"] if sheet else None},
    }
    return view, sheet


def _public(x: dict) -> dict:
    return {**{k: x[k] for k in ("symbol", "currency", "side", "size", "entry", "exit", "gross", "fees", "net", "mult")},
            "entry_time": x["entry_time"].isoformat() if x["entry_time"] else None, "exit_time": x["exit_time"].isoformat()}


def _build(header, rows, cols, kind, fmt, o, order, dec, zone, rejected, ignored, warnings, unknown) -> tuple[list[dict], list[dict]]:
    points = {str(k): float(v) for k, v in (o.get("points") or {}).items()}
    if any(not 0 < v < 1e9 for v in points.values()):
        raise ValueError("La valeur du point doit être un nombre positif.")
    title_money = next((m[0].upper() for f in ("pnl", "price", "entry") if f in cols if (m := re.search(rf"\b(?:{MONEY})\b", header[cols[f]].lower()))), "")
    seen, copies, coins = set(), 0, Counter()
    got: list[tuple[int, dict]] = []

    def no(line, why, row):
        rejected.append({"line": line, "reason": REASONS[why], "cells": [safe(c) for c in row[:20]]})
    for line, row in rows:
        c = {f: row[i].strip() for f, i in cols.items()}
        word = plain(c.get("side", ""))
        if word in CASH or plain(c.get("symbol", "")) in CASH:
            ignored["Mouvements d'argent"] += 1
            continue
        if "status" in c and plain(c["status"]) not in DONE:
            ignored["Ordres non exécutés et sous-totaux"] += 1
            continue
        stamps = [c[f] for f in TIMES if c.get(f)]
        if not stamps or not c.get("symbol", "x") and not c.get("side", ""):
            ignored["Lignes sans trade (titres, totaux)"] += 1
            continue
        if word.endswith((" limit", " stop", " stop limit")) and kind != "pairs":
            ignored["Ordres non exécutés et sous-totaux"] += 1
            continue
        r: dict = {"symbol": _symbol(c.get("symbol", "") or str(o.get("symbol") or "")), "currency": re.sub(r"[^A-Z]", "", c.get("currency", "").upper())[:5] or title_money}
        bad = None if r["symbol"] or kind == "pairs" else "symbol"
        for f in TIMES:
            if f in c:
                x = when(c[f], order) if c[f] else None
                if x is None and (c[f] or f != "entry_time"):
                    bad = bad or "date"
                r[f] = to_utc(x[0], zone) if x else None
        for f in NUMBERS:
            if f in c:
                v = number(c[f], dec) if c[f] else None
                if v is None and (c[f] not in ("", "-", "--") or f not in ("pnl", "fees", "fees2", "swap", "multiplier")):
                    bad = bad or "number"
                r[f] = v
        if not bad and r.get("size") == 0:
            ignored["Ordres non exécutés et sous-totaux"] += 1
            continue
        if kind in ("trades", "fills"):
            if "side" in c:
                r["side"] = 1 if word in BUY else -1 if word in SELL else 0
            else:
                r["side"] = int(np.sign(r.get("size") or 0))  # a signed quantity
            if not r["side"]:
                bad = bad or "side"
            if fmt and fmt.invert:
                r["side"] = -r["side"]
        if not bad and any(r[f] is not None and r[f] <= 0 for f in ("entry", "exit", "price", "buy", "sell") if f in r) and not (o.get("negative")):
            bad = "price"
        if bad:
            no(line, bad, row)
            continue
        key = tuple(row)
        if key in seen:
            if c.get("id"):
                no(line, "twice", row)
                continue
            copies += 1
        seen.add(key)
        r["size"] = abs(r["size"])
        unit = (_bare(c.get("fees", ""))[2] or re.sub(r"[^A-Z0-9]", "", c.get("fee_unit", "").upper())) if kind == "fills" else ""
        pair = re.sub(r"[^A-Z0-9]", "", r["symbol"].upper())
        if unit and r.get("fees") and not pair.endswith(unit) and unit != r["currency"]:
            if pair.startswith(unit):  # paid in the coin itself: that much less is held
                if r["side"] > 0 and fmt and fmt.spot:
                    r["size"] -= abs(r["fees"])
                r["fees"] = abs(r["fees"]) * r["price"]
            else:
                coins[unit] += 1
                r["fees"] = 0.0
        r["id"], r["id2"], r["word"] = c.get("id", ""), c.get("id2", ""), word
        got.append((line, r))
    for unit, n in coins.items():
        warnings.append(f"{n} frais payés en {unit} ne sont pas comptés : leur valeur n'est pas dans le fichier.")
    if copies:
        warnings.append(f"{copies} lignes identiques sans numéro ont été gardées. Vérifie que ce sont bien des trades distincts.")
    # Costs are positive once paid, whatever the sign the broker writes.
    for f in ("fees", "fees2"):
        v = [r[f] for _, r in got if r.get(f)]
        flip = -1 if sum(x < 0 for x in v) > len(v) / 2 else 1
        for _, r in got:
            r[f] = flip * (r.get(f) or 0.0)
    for _, r in got:
        r["fees"] += r["fees2"] - (r.get("swap") or 0.0)  # a swap is written as it moves the account

    def worth(r) -> float:
        if r.get("multiplier"):
            return r["multiplier"]
        if r["symbol"] in points:
            return points[r["symbol"]]
        name = root(r["symbol"])
        if name in POINTS:
            return POINTS[name]
        if (name or r["symbol"].upper() in POINTS or PAIR.match(r["symbol"].upper())) and r.get("pnl") is None:  # ES is a future and a share, 1 of EURUSD is a euro or a lot
            unknown[r["symbol"]] = 1.0
        return 1.0
    if kind == "fills":
        reported = any(r.get("pnl") for _, r in got)
        if not reported and "pnl" in cols:
            cols.pop("pnl")
        fills = [Fill(line, r["symbol"], r["side"], r["size"], r["price"], r["time"], r["fees"], (r.get("pnl") or 0.0) if reported else None, r["currency"], worth(r)) for line, r in got]
        trades, still, orphans = rounds(fills, o.get("group", "position"), bool(fmt and fmt.spot))
        for f in orphans:
            rejected.append({"line": f.line, "reason": REASONS["sold"], "cells": [f.symbol, str(f.size), str(f.price)]})
        return trades, still
    out = []
    if kind == "pairs":
        both: dict[str, dict] = defaultdict(dict)
        for line, r in got:
            leg = "out" if re.search(r"\b(exit|sortie|close)\b", r["word"]) else "in" if re.search(r"\b(entry|entree|open)\b", r["word"]) else ""
            side = 1 if "long" in r["word"] else -1 if re.search(r"short|court", r["word"]) else 0
            if not leg or not side:
                rejected.append({"line": line, "reason": REASONS["side"], "cells": [safe(r["word"])]})
                continue
            both[r["id"]][leg] = (line, {**r, "side": side})
        got = []
        for i, legs in both.items():
            if len(legs) < 2:
                line, r = next(iter(legs.values()))
                rejected.append({"line": line, "reason": REASONS["half"], "cells": [safe(i), safe(r["word"])]})
                continue
            (line, a), (_, b) = legs["in"], legs["out"]
            got.append((line, {**b, "symbol": a["symbol"] or "?", "entry": a["price"], "exit": b["price"], "entry_time": a["time"], "exit_time": b["time"]}))
    for line, r in got:
        if kind == "legs":
            long = r["buy_time"] < r["sell_time"] or r["buy_time"] == r["sell_time"] and not (r["id"].isdigit() and r["id2"].isdigit() and int(r["id"]) > int(r["id2"]))
            a, b = ("buy", "sell") if long else ("sell", "buy")
            r.update(side=1 if long else -1, entry=r[a], exit=r[b], entry_time=r[f"{a}_time"], exit_time=r[f"{b}_time"])
        if r.get("entry_time") and r["entry_time"] > r["exit_time"]:
            rejected.append({"line": line, "reason": REASONS["order"], "cells": [r["symbol"], r["entry_time"].isoformat(), r["exit_time"].isoformat()]})
            continue
        m = worth(r)
        gross = r["pnl"] if r.get("pnl") is not None else (r["exit"] - r["entry"]) * r["side"] * r["size"] * m
        out.append({k: r.get(k) for k in ("symbol", "currency", "side", "size", "entry", "exit", "entry_time", "exit_time", "fees")} | {"gross": gross, "mult": m, "line": line})
    return out, []


def _implied(trades: list[dict]) -> None:
    """Money of one point, read in the results themselves when the broker gives them."""
    by = defaultdict(list)
    for x in trades:
        move = (x["exit"] - x["entry"]) * x["side"] * x["size"]
        if abs(move) > 1e-12 and abs(x["exit"] / x["entry"] - 1) > 1e-6:
            by[x["symbol"]].append(x["gross"] / move)
    for x in trades:
        v = by.get(x["symbol"])
        x["mult"] = float(np.median(v)) if v and np.median(v) > 0 else None


def _net_or_gross(trades: list[dict]) -> bool | None:
    """Is the result after costs? The reading under which one point has a steady value wins, if it wins clearly."""
    spread = {}
    for net in (True, False):
        worst = []
        for s in {x["symbol"] for x in trades}:
            v = [(x["gross"] + (x["fees"] if net else 0)) / m for x in trades if x["symbol"] == s and x["fees"] and abs(m := (x["exit"] - x["entry"]) * x["side"] * x["size"]) > 1e-12]
            if len(v) >= 5 and np.median(v):
                worst.append(float(np.median(np.abs(np.array(v) / np.median(v) - 1))))
        if not worst:
            return None
        spread[net] = float(np.mean(worst))
    a, b = spread[True], spread[False]
    return True if a < b / 5 and a < 0.02 else False if b < a / 5 and b < 0.02 else None


def _coherence(trades: list[dict]) -> float | None:
    """Share of trades whose result agrees with their prices, at 10% (a currency moves) or a cent."""
    ok = [abs(x["gross"] - (m := (x["exit"] - x["entry"]) * x["side"] * x["size"] * x["mult"])) <= max(0.1 * abs(m), 0.02) for x in trades if x["mult"]]
    return float(np.mean(ok)) if len(ok) >= 3 else None


def _quality(lines: int, rejected: list, trades: list, fit: float | None, fees: bool, still: list) -> dict:
    read = 1 - len(rejected) / lines if lines else 0.0
    twice = sum(r["reason"] == REASONS["twice"] for r in rejected)
    parts = [("Lignes lues", 45 * read, 45, f"{lines - len(rejected)} sur {lines}"),
             ("Résultat conforme aux prix", 25 * (0.5 if fit is None else fit), 25, "Pas vérifiable" if fit is None else f"{100 * fit:.0f}% des trades"),
             ("Frais présents", 15 * fees, 15, "Oui" if fees else "Non"),
             ("Sans doublon", 5 * (not twice), 5, f"{twice} doublons" if twice else "Oui"),
             ("Positions toutes fermées", 10 * (not still), 10, f"{len(still)} encore ouvertes" if still else "Oui")]
    return {"score": round(sum(p[1] for p in parts)) if trades else 0, "parts": [{"label": a, "points": round(b, 1), "max": c, "detail": d} for a, b, c, d in parts]}


# ---------------------------------------------------------------- storage

def _folder():
    f = data.home() / "journal"
    f.mkdir(exist_ok=True, mode=0o700)
    return f


def _file(jid: str):
    if not re.fullmatch(r"[0-9a-f]{12}", jid):
        raise KeyError("unknown journal")
    return _folder() / f"{jid}.json"


def _store(j: dict) -> None:
    f = _file(j["id"])
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        json.dump(j, out)
    data.swap(tmp, f)


def load(jid: str) -> dict:
    if not _file(jid).exists():
        raise KeyError("unknown journal")
    return json.loads(_file(jid).read_text())


def journals() -> list[dict]:
    def line(j):
        t = j["trades"]
        ends = [x["exit_time"] for x in t]
        return {**{k: j[k] for k in ("id", "name", "created", "sources")}, "trades": len(t), "net": sum(x["net"] for x in t), "currencies": sorted({x["currency"] for x in t}),
                "start": min(ends, default=None), "end": max(ends, default=None)}
    return sorted((line(json.loads(f.read_text())) for f in _folder().glob("*.json")), key=lambda j: j["created"], reverse=True)


def save(did: str, options: dict, name: str = "", into: str | None = None) -> dict:
    """Last step. Added to a journal, a trade already there is not counted twice."""
    d = _draft(did)
    view, trades = _read(d, options, did)
    if view["questions"]:
        raise ValueError("Réponds d'abord aux questions sur ce fichier : " + " ".join(q["text"] for q in view["questions"]))
    if not trades:
        raise ValueError("Aucun trade lisible dans ce fichier.")
    source = {"file": view["file"], "format": view["format_label"], "tz": view["tz"], "trades": len(trades), "rejected": view["rejected_count"], "score": view["quality"]["score"],
              "on": datetime.now(UTC).isoformat()}
    with _lock:
        j = load(into) if into else {"id": uuid.uuid4().hex[:12], "name": "", "created": datetime.now(UTC).isoformat(), "sources": [], "trades": []}
        j["name"] = name.strip()[:120] or j["name"] or view["file"]

        def key(t):
            return (t["symbol"], t["side"], t["entry_time"], t["exit_time"], round(t["size"], 8), round(t["entry"], 8), round(t["exit"], 8))
        have, new = Counter(map(key, j["trades"])), []
        for t in trades:
            if have[key(t)] > 0:
                have[key(t)] -= 1
            else:
                new.append(t)
        j["trades"] = sorted(j["trades"] + new, key=lambda t: t["exit_time"])
        j["sources"].append({**source, "added": len(new)})
        _store(j)
        _drafts.pop(did, None)
    return {"id": j["id"], "name": j["name"], "added": len(new), "already": len(trades) - len(new), "trades": len(j["trades"])}


def remove(jid: str) -> None:
    if not _file(jid).exists():
        raise KeyError("unknown journal")
    _file(jid).unlink()


# ---------------------------------------------------------------- analysis

def interval(x: np.ndarray, draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the average trade: resampled by blocks, which keeps streaks together."""
    n, size = len(x), max(1, round(len(x) ** (1 / 3)))
    rng, out = np.random.default_rng(seed), []
    for k in range(0, draws, 500):
        first = rng.integers(0, n, (min(500, draws - k), math.ceil(n / size)))
        out.append(x[((first[:, :, None] + np.arange(size)) % n).reshape(len(first), -1)[:, :n]].mean(axis=1))
    return tuple(float(v) for v in np.percentile(np.concatenate(out), [2.5, 97.5]))


def luck(x: np.ndarray, group: np.ndarray, draws: int = 1000, seed: int = 0) -> float | None:
    """Chance that groups drawn at random differ as much as these ones (sum over groups of size x squared distance to the mean)."""
    g = np.unique(group, return_inverse=True)[1]
    k = g.max() + 1 if len(g) else 0
    if k < 2 or len(x) < 20:
        return None
    size, y, rng = np.bincount(g), x - x.mean(), np.random.default_rng(seed)

    def stat(v):
        return (np.bincount(g, v, k) ** 2 / size).sum()
    real = stat(y)
    return float((1 + sum(stat(rng.permutation(y)) >= real * (1 - 1e-12) for _ in range(draws))) / (draws + 1))


DURATIONS = [(60, "Moins de 1 min"), (300, "1 à 5 min"), (900, "5 à 15 min"), (3600, "15 à 60 min"), (14400, "1 à 4 h"), (86400, "4 à 24 h"), (float("inf"), "Plus d'un jour")]


def _line(x: np.ndarray, **more) -> dict:
    return {**more, "n": len(x), "net": float(x.sum()), "mean": float(x.mean()) if len(x) else None, "win": float((x > 0).mean()) if len(x) else None, "enough": len(x) >= MIN_GROUP}


def _by(x: np.ndarray, group: np.ndarray, names=None) -> dict:
    rows = [_line(x[group == g], key=g if isinstance(g, str) else int(g), **({"label": names[int(g)]} if names else {})) for g in np.unique(group)]
    return {"rows": rows, "p": luck(x, group)}


def as_result(net: np.ndarray, at: pd.Series, cash: float, low: np.ndarray | None = None, high: np.ndarray | None = None) -> Result:
    """The journal as an account, one point per closed trade, for the simulations written for backtests. `low` and `high`: worst and best open result of each trade."""
    eq = cash + np.r_[0, np.cumsum(net)]
    if eq.min() <= 0:
        raise ValueError("Ce capital est trop petit : les pertes du journal le vident. Indique le capital réel du compte.")
    before = eq[:-1]
    worst = np.r_[cash, np.minimum(eq[1:], before + (0 if low is None else low))]
    best = np.r_[cash, np.maximum(eq[1:], before + (0 if high is None else high))]
    i = np.arange(1, len(eq))
    trades = np.zeros((len(net), 8))
    trades[:, 0], trades[:, 1], trades[:, 6] = i, i, net
    return Result(pd.concat([at.iloc[:1], at], ignore_index=True), eq, worst, np.r_[0.0, np.ones(len(net))], trades, {}, best)


def replay(r: Result, rules: prop.Rules) -> dict:
    """The rules of the account applied to the days as they really happened, one after the other."""
    days, calendar = prop.daily(r)
    n, at = len(days.ret), 0
    dates = sorted(set(r.timestamps.dt.strftime("%Y-%m-%d")))
    pay = np.array([0, 0, 0, 0, 0, np.inf, 0, 1, 0], "float64")
    x, order = tuple(np.ascontiguousarray(v, "float64") for v in days), np.arange(n)
    kind, lock, steady = rules.drawdown, rules.lock, rules.consistency
    if not rules.targets:
        kind, lock, steady = rules.drawdown_funded or kind, lock if rules.lock_funded is None else rules.lock_funded, rules.consistency_funded
    lock = np.inf if lock is None else float(lock)
    state = phase = room = 0
    for done, target in enumerate(rules.targets or (0.0,)):
        room, phase = min(n - at, rules.max_days or n), done + 1
        state, spent, _ = prop._phase(x, order, at, 1.0, target, rules.max_loss, prop.DRAWDOWN[kind], lock, rules.daily_loss, rules.daily_ends_account, rules.min_days, room, steady,
                                      pay, calendar, np.empty(0), 0) if room else (3, 0, 0.0)
        at += spent
        if state != prop.PASSED:
            break
    late = state == 3 and rules.max_days and room == rules.max_days
    names = {prop.LOST_DAY: "daily_loss", prop.LOST_TOTAL: "total_loss", 3: "timeout" if late else "running", prop.PASSED: "passed"}
    return {"state": names[state], "phase": phase, "phases": len(rules.targets), "days": at, "date": dates[min(at, n) - 1]}


def excursions(trades: list[dict], bars: pd.DataFrame) -> dict:
    """Worst (MAE) and best (MFE) open result of each trade the series covers, in price and in money. Whole bars are read: the first and the last may add a little.
    The entry and exit prices count too: MAE is never smaller than the loss before costs, and a winner never keeps more than its MFE.
    Refused when the prices of the file are not those of the series: wrong market, adjusted contract or wrong time zone."""
    ts = bars["timestamp"].dt.as_unit("ns").astype("int64").to_numpy()
    h, low = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    step = int(np.median(np.diff(ts)))
    ok = [i for i, t in enumerate(trades) if t["entry_time"]]

    def ns(k):
        return pd.to_datetime([trades[i][k] for i in ok], utc=True, format="ISO8601").as_unit("ns").asi8
    start, end = ns("entry_time"), ns("exit_time")
    price = np.array([trades[i]["entry"] for i in ok])

    def inside(shift):
        a = np.searchsorted(ts, start + shift, "right") - 1
        seen = (a >= 0) & (start + shift < ts[np.maximum(a, 0)] + step)
        a = np.maximum(a, 0)
        return a, seen, seen & (price >= low[a] * 0.9995) & (price <= h[a] * 1.0005)
    a, seen, fits = inside(0)
    if seen.sum() < 5:
        raise ValueError("Cette série couvre moins de 5 trades du journal. Choisis le même marché sur la même période.")
    share = fits.sum() / seen.sum()
    if share < 0.6:
        hours = {k: (lambda s: s[2].sum() / max(1, s[1].sum()))(inside(k * 3_600_000_000_000)) for k in range(-12, 13) if k}
        k = max(hours, key=hours.get)
        if hours[k] > 0.9:
            raise ValueError(f"Les heures du journal semblent décalées de {-k:+d} h par rapport à cette série. Importe le fichier avec un autre fuseau horaire.")
        raise ValueError(f"Les prix du journal ne sont pas ceux de cette série ({100 * share:.0f}% concordent). Choisis le même contrat.")
    b = np.maximum(np.searchsorted(ts, end, "left") - 1, a)
    rows = []
    for j in np.flatnonzero(fits):
        t = trades[ok[j]]
        top, bottom, s = h[a[j]:b[j] + 1].max(), low[a[j]:b[j] + 1].min(), t["side"]
        end_ = s * (t["exit"] - t["entry"])  # the exit price was really traded, even when its bar is not read
        down, up = min(0.0, end_, s * ((bottom if s > 0 else top) - t["entry"])), max(0.0, end_, s * ((top if s > 0 else bottom) - t["entry"]))
        m = t["size"] * t["mult"] if t["mult"] else None
        rows.append({"i": ok[j], "mae": down, "mfe": up, "mae_money": min(down * m, t["gross"]) if m else None, "mfe_money": max(up * m, t["gross"], t["net"]) if m else None, "net": t["net"]})
    k = [r for r in rows if r["mae_money"] is not None]
    lost, won = [r for r in k if r["net"] < 0], [r for r in k if r["net"] > 0]

    def mean(x, f):
        return float(np.mean([r[f] for r in x])) if x else None
    return {"covered": len(rows), "of": len(trades), "match": float(share), "rows": rows[:3000], "winners_mae": mean(won, "mae_money"), "losers_mae": mean(lost, "mae_money"),
            "winners_mfe": mean(won, "mfe_money"),
            "losers_mfe": mean(lost, "mfe_money"), "given_back": float(np.mean([r["mfe_money"] >= -r["net"] for r in lost])) if lost else None,
            "kept": float(sum(r["net"] for r in won) / sum(r["mfe_money"] for r in won)) if won and sum(r["mfe_money"] for r in won) > 0 else None}


def _habits(t: pd.DataFrame, x: np.ndarray, start: np.ndarray, end: np.ndarray, day: np.ndarray) -> dict:
    """What changes after a loss, and on the days with many trades. The trade before is the last one already closed when this one opens."""
    size = t["size"].to_numpy(float) / t.groupby("symbol")["size"].transform("median").to_numpy(float)
    order = np.argsort(end, kind="stable")
    before = np.searchsorted(end[order], start, "right") - 1
    has = before >= 0
    prev = order[np.maximum(before, 0)]
    has &= prev != np.arange(len(x))
    delay = (start - end[prev]) / 6e10
    out = {}
    lost, won = has & (x[prev] < 0), has & (x[prev] > 0)
    for name, m in (("after_loss", lost), ("after_win", won)):
        out[name] = {**_line(x[m]), "size": float(size[m].mean()) if m.any() else None, "wait": float(np.median(delay[m])) if m.any() else None}
    both = lost | won
    out["p"] = luck(x[both], lost[both]) if both.any() else None
    out["p_size"] = luck(size[both], lost[both]) if both.any() else None
    quick = lost & (delay <= 5) & (size > size[prev] * 1.01)
    out["revenge"] = _line(x[quick])  # within five minutes after a loss, and larger
    days, count = np.unique(day, return_counts=True)
    usual = float(np.median(count))
    busy = np.isin(day, days[count >= max(2 * usual, usual + 2)])
    out["busy"] = {"usual": usual, "from": max(2 * usual, usual + 2), "days": int((count >= max(2 * usual, usual + 2)).sum()), "of": len(days), "on": _line(x[busy]), "other": _line(x[~busy]),
                   "p": luck(x, busy) if busy.any() and not busy.all() else None}
    rank = pd.Series(1, range(len(x))).iloc[np.argsort(start, kind="stable")].groupby(day[np.argsort(start, kind="stable")]).cumsum().sort_index().to_numpy()
    out["rank"] = _by(x, np.minimum(rank, 10))
    return out


def analyse(trades: list[dict], clock: str = "UTC", cash: float = 10_000.0, currency: str | None = None, symbol: str | None = None,
            side: int | None = None, start: str | None = None, end: str | None = None,
            bars: pd.DataFrame | None = None, rules: prop.Rules | None = None, seed: int = 0) -> dict:
    """Everything is in the currency of the account, after costs, unless said otherwise. Hours are those of the entry."""
    money = Counter(t["currency"] for t in trades)
    currency = money.most_common(1)[0][0] if currency is None and money else currency
    keep = [t for t in trades if t["currency"] == currency and (symbol is None or t["symbol"] == symbol) and (side is None or t["side"] == side)
            and (start is None or t["exit_time"][:10] >= start) and (end is None or t["exit_time"][:10] <= end)]
    if not keep:
        raise ValueError("Aucun trade avec ces filtres. Élargis la sélection.")
    zone = _zone_ok(clock)
    t = pd.DataFrame(keep)
    x, gross, fees = (t[k].to_numpy(float) for k in ("net", "gross", "fees"))
    out_at = pd.Series(pd.to_datetime(t["exit_time"], utc=True, format="ISO8601")).dt.as_unit("ns")
    in_at = pd.Series(pd.to_datetime(t["entry_time"], utc=True, format="ISO8601")).dt.as_unit("ns")
    known = in_at.notna().to_numpy()
    at = in_at.where(known, out_at)
    local = at.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7) if zone == "mt" else at.dt.tz_convert(ZoneInfo(zone) if zone[0] not in "+-" else zone)
    day = (local.dt.year * 10000 + local.dt.month * 100 + local.dt.day).to_numpy()
    win, loss = x[x > 0], x[x < 0]
    curve = np.r_[0, np.cumsum(x)]
    low, high = interval(x, seed=seed) if len(x) >= 10 else (None, None)
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    mean = float(x.mean())
    held = ((out_at - in_at).dt.total_seconds()).to_numpy()
    bucket = np.searchsorted([b for b, _ in DURATIONS], np.where(known, held, 0), "right")
    lo, hi = np.percentile(x, [1, 99])
    count, edges = np.histogram(np.clip(x, lo, hi), 30, (lo, hi) if hi > lo else (lo - 1, hi + 1))
    out = {
        "currency": currency, "currencies": dict(money), "trades": len(x), "left_out": len(trades) - len(x), "clock": clock, "start": t["exit_time"].iloc[0], "end": t["exit_time"].iloc[-1],
        "net": float(x.sum()), "gross": float(gross.sum()), "fees": float(fees.sum()), "win_rate": float((x > 0).mean()), "average_win": float(win.mean()) if len(win) else None,
        "average_loss": float(loss.mean()) if len(loss) else None, "average": mean, "median": float(np.median(x)), "profit_factor": float(win.sum() / -loss.sum()) if len(loss) else None,
        "largest_win": float(x.max()), "largest_loss": float(x.min()), "max_drawdown": float((np.maximum.accumulate(curve) - curve).max()), "average_low": low, "average_high": high,
        "proven": None if low is None else bool(low > 0 or high < 0), "needed": int(np.ceil((1.96 + 0.84) ** 2 * sd**2 / mean**2)) if mean and sd else None,
        "without_best_five": float(np.sort(x)[:-5].sum()) if len(x) > 5 else None,
        "costs": {"per_trade": float(fees.mean()), "of_gains": float(fees.sum() / gross[gross > 0].sum()) if (gross > 0).any() else None, "turned_negative": int(((gross > 0) & (x <= 0)).sum())},
        "by": {"hour": _by(x, local.dt.hour.to_numpy()), "weekday": _by(x, local.dt.day_of_week.to_numpy()), "symbol": _by(x, t["symbol"].to_numpy(str)), "side": _by(x, t["side"].to_numpy()),
               "duration": _by(x[known], bucket[known], [n for _, n in DURATIONS]) if known.any() else None, "month": _by(x, (local.dt.year * 100 + local.dt.month).to_numpy())},
        "distribution": {"count": count.tolist(), "low": float(edges[0]), "high": float(edges[-1])},
        "curve": [{"time": a, "value": float(v)} for a, v in zip(t["exit_time"], curve[1:], strict=True)][:5000],
        "habits": _habits(t.reset_index(drop=True), x, at.astype("int64").to_numpy(), out_at.astype("int64").to_numpy(), day),
        "excursions": None, "prop": None, "monte_carlo": None, "notes": [], "say": "",
    }
    worst = best = None
    if bars is not None:
        out["excursions"] = e = excursions(keep, bars)
        if e["covered"] == len(keep) and all(r["mae_money"] is not None for r in e["rows"]) and len(keep) <= 3000:
            worst, best = (np.array([r[k] for r in e["rows"]]) for k in ("mae_money", "mfe_money"))
    if len(x) >= 10:
        try:
            r = as_result(x, out_at, cash, worst, best)
            out["monte_carlo"] = robust.monte_carlo(r, "blocks", 2000, seed=seed)
            if rules:
                days = len(prop.daily(r)[0].ret)
                out["prop"] = {"real": replay(r, rules), "days": days, "drawn": prop.challenge(r, rules) if days >= 30 else None, "open_losses": worst is not None}
                if worst is None:
                    out["notes"].append("Les pertes en cours de trade ne sont pas connues. Le compte réel a pu passer plus près des limites que ce calcul.")
        except ValueError as e:
            out["notes"].append(str(e))
    out["say"] = _verdict(out)
    return out


def _verdict(o: dict) -> str:
    if o["average_low"] is None:
        return f"{o['trades']} trades : trop peu pour conclure."
    if not o["proven"]:
        return f"Sur {o['trades']} trades, le résultat moyen peut encore venir du hasard."
    small = " Moins de 100 trades : à confirmer." if o["trades"] < 100 else ""
    return f"Sur {o['trades']} trades, le résultat moyen est {'positif' if o['average'] > 0 else 'négatif'} au-delà du hasard. Cela ne dit rien des prochains trades.{small}"
