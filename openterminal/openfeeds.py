"""Free sources besides candles: order book and trades, perpetual contracts, options, on-chain figures, official news, insider trades.

Nothing here needs a key or an account, and nothing is sent but the question itself. Each source has its own page of rules, a minimum time between two
requests and a local copy, so that an open screen never hammers it. A source that fails says why, and its last good answer is shown with its age.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin

import httpx

from .data import home, swap

AGENT = "terminal-open-source/1.0"
transport: httpx.BaseTransport | None = None  # replaced by the tests


@dataclass(frozen=True)
class Source:
    id: str
    label: str
    kind: str
    gives: str
    licence: str
    delay: str
    page: str
    pause: float = 0.2   # seconds between two requests to this source
    probe: str = ""      # a light address that proves that the source answers
    body: dict | None = None


PUBLIC = "Titres et liens officiels, source affichée. Conditions propres à chaque institution"
SOURCES = {s.id: s for s in [
    Source("exchanges", "Carnets et transactions", "carnet", "Carnet d'ordres et transactions des plateformes crypto", "Données publiques, usage personnel, conditions propres à chaque plateforme",
           "direct", "https://docs.ccxt.com", 0, "https://data-api.binance.vision/api/v3/ping"),
    Source("binance", "Binance Futures", "derives", "Financement, positions ouvertes, ratio acheteurs/vendeurs", "Données publiques, usage personnel selon les conditions de Binance", "direct",
           "https://developers.binance.com/docs/derivatives", 0.1, "https://fapi.binance.com/fapi/v1/ping"),
    Source("binance_archive", "Archive Binance", "derives", "Positions ouvertes et ratios depuis 2020", "CC BY-NC-SA 4.0, et trading personnel autorisé", "1 jour",
           "https://github.com/binance/binance-public-data", 0, "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip.CHECKSUM"),
    Source("bybit", "Bybit", "derives", "Financement, positions ouvertes, ratio acheteurs/vendeurs", "Données publiques, usage personnel selon les conditions de Bybit", "direct",
           "https://bybit-exchange.github.io/docs/v5/intro", 0.1, "https://api.bybit.com/v5/market/time"),
    Source("okx", "OKX", "derives", "Financement, positions ouvertes, liquidations", "Données publiques, usage personnel selon l'accord API d'OKX", "direct",
           "https://www.okx.com/docs-v5/en/", 0.12, "https://www.okx.com/api/v5/public/time"),
    Source("hyperliquid", "Hyperliquid", "derives", "Perpétuels crypto, indices, actions et matières premières, financement, positions ouvertes, carnet",
           "Données publiques, usage personnel selon les conditions de Hyperliquid", "direct", "https://hyperliquid.gitbook.io/hyperliquid-docs", 0.15,
           "https://api.hyperliquid.xyz/info", {"type": "exchangeStatus"}),
    Source("deribit", "Deribit", "options", "Chaîne d'options Bitcoin et Ethereum", "Usage personnel seulement, pas de rediffusion", "direct", "https://docs.deribit.com", 0.5,
           "https://www.deribit.com/api/v2/public/test"),
    Source("coinmetrics", "Coin Metrics Community", "onchain", "Adresses actives, capitalisation sur prix d'achat, frais, minage", "CC BY-NC 4.0, usage non commercial, source à citer", "1 jour",
           "https://docs.coinmetrics.io", 0.7, "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets=btc&metrics=PriceUSD&page_size=1"),
    Source("defillama", "DefiLlama", "onchain", "Stablecoins en circulation, argent déposé dans la finance décentralisée", "Interface publique, usage personnel non commercial", "1 jour",
           "https://api-docs.defillama.com", 0.5, "https://api.llama.fi/v2/historicalChainTvl/Bitcoin"),
    Source("feargreed", "Alternative.me", "onchain", "Indice peur et avidité crypto", "Libre, le nom Alternative.me doit rester affiché à côté du chiffre", "1 jour",
           "https://alternative.me/crypto/fear-and-greed-index/", 1, "https://api.alternative.me/fng/?limit=1"),
    Source("sec", "SEC EDGAR", "inities", "Achats et ventes des dirigeants (formulaire 4)", "Domaine public, 10 demandes par seconde au plus", "2 jours ouvrés au plus après l'opération",
           "https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data", 0.25, "https://data.sec.gov/submissions/CIK0000320193.json"),
]}
NEWS = {k: (label, zone, url) for k, label, zone, url in [
    ("fed", "Réserve fédérale", "US", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("fed_speeches", "Réserve fédérale, discours", "US", "https://www.federalreserve.gov/feeds/speeches.xml"),
    ("ecb", "Banque centrale européenne", "EU", "https://www.ecb.europa.eu/rss/press.html"),
    ("boe", "Banque d'Angleterre", "UK", "https://www.bankofengland.co.uk/rss/news"),
    ("boj", "Banque du Japon", "JP", "https://www.boj.or.jp/en/rss/whatsnew.xml"),
    ("snb", "Banque nationale suisse", "CH", "https://www.snb.ch/public/en/rss/news"),
    ("boc", "Banque du Canada", "CA", "https://www.bankofcanada.ca/content_type/press-releases/feed/"),
    ("rba", "Banque de réserve d'Australie", "AU", "https://www.rba.gov.au/rss/rss-cb-media-releases.xml"),
    ("bis", "Banque des règlements internationaux", "INT", "https://www.bis.org/doclist/all_pressrels.rss"),
    ("bea", "BEA, croissance et inflation PCE", "US", "https://apps.bea.gov/rss/rss.xml"),
    ("census", "Census, ventes et logement", "US", "https://www.census.gov/economic-indicators/indicator.xml"),
    ("eia", "EIA, énergie", "US", "https://www.eia.gov/rss/press_rss.xml"),
    ("sec_news", "SEC, communiqués", "US", "https://www.sec.gov/news/pressreleases.rss"),
    ("cftc", "CFTC, communiqués", "US", "https://www.cftc.gov/RSS/RSSGP/rssgp.xml"),
    ("esma", "ESMA, autorité européenne", "EU", "https://www.esma.europa.eu/rss.xml"),
]}
SOURCES.update({k: Source(k, label, "actualites", "Communiqués officiels, avec titre, date et lien", PUBLIC, "quelques minutes", url, 1, url) for k, (label, _, url) in NEWS.items()})

_state: dict[str, dict] = defaultdict(dict)       # last answer or failure of each source
_gates: dict[str, threading.Lock] = defaultdict(threading.Lock)
_last: dict[str, float] = {}
_copies: OrderedDict[str, tuple[float, object]] = OrderedDict()
_busy: dict[str, threading.Lock] = defaultdict(threading.Lock)


# ---------------------------------------------------------------- asking politely

def ask(source: str, url: str, params: dict | None = None, body: dict | None = None, timeout: float = 20) -> httpx.Response:
    s = SOURCES[source]
    with _gates[source]:
        left = _last.get(source, 0) + s.pause - time.monotonic()
        if left > 0:
            time.sleep(left)
        _last[source] = time.monotonic()
    start = time.monotonic()
    why = None
    try:
        with httpx.Client(timeout=timeout, transport=transport, follow_redirects=True, headers={"User-Agent": AGENT}) as http:
            r = http.request("POST" if body else "GET", url, params=params, json=body)
        if r.status_code == 429:
            why = f"{s.label} reçoit trop de demandes, attends une minute"
        elif r.status_code in (401, 403, 451):
            why = f"{s.label} refuse l'accès depuis cette connexion ({r.status_code})"
        elif r.status_code >= 400:
            why = f"{s.label} a répondu {r.status_code}, réessaie plus tard"
    except httpx.TimeoutException:
        why = f"{s.label} met trop de temps à répondre, réessaie plus tard"
    except httpx.HTTPError as e:
        why = f"{s.label} est injoignable ({type(e).__name__}), vérifie ta connexion"
    if why:
        _state[source].update(ok=False, error=why, failed=_now())
        raise ValueError(why)
    _state[source].update(ok=True, error=None, at=_now(), ms=round((time.monotonic() - start) * 1000))
    return r


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="seconds")


def kept(key: str, seconds: float, build) -> dict:
    """Local copy in memory. When the source is down, the last answer comes back with `stale` and the reason."""
    with _busy[key]:
        old = _copies.get(key)
        if old and time.time() - old[0] < seconds:
            return {**old[1], "age": round(time.time() - old[0], 1), "stale": False}
        try:
            new = build()
        except ValueError as e:
            if not old:
                raise
            return {**old[1], "age": round(time.time() - old[0], 1), "stale": True, "error": str(e)}
        _copies[key] = (time.time(), new)
        _copies.move_to_end(key)
        while len(_copies) > 200:
            _copies.popitem(last=False)
        return {**new, "age": 0, "stale": False}


def on_disk(path: str, build) -> bytes:
    """For what never changes once published."""
    f = home() / "cache" / "openfeeds" / path
    if not f.exists():
        raw = build()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(raw)
        swap(tmp, f)
        return raw
    return f.read_bytes()


def num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def each(jobs: dict) -> tuple[dict, dict]:
    """Runs several questions at once. Returns the answers, and the failures as sentences."""
    good, bad = {}, {}
    with ThreadPoolExecutor(8) as pool:
        for k, f in [(k, pool.submit(j)) for k, j in jobs.items()]:
            try:
                good[k] = f.result()
            except ValueError as e:
                bad[k] = str(e)
            except (KeyError, IndexError, TypeError, AttributeError):
                bad[k] = f"{SOURCES[k].label if k in SOURCES else k} a envoyé une réponse inattendue"
    return good, bad


def sources() -> list[dict]:
    return [{"id": s.id, "label": s.label, "kind": s.kind, "gives": s.gives, "licence": s.licence, "delay": s.delay, "page": s.page, "key": False,
             "ok": _state[s.id].get("ok"), "at": _state[s.id].get("at"), "ms": _state[s.id].get("ms"), "error": _state[s.id].get("error")} for s in SOURCES.values()]


def check() -> list[dict]:
    """One light request to each source, at most once a minute."""
    kept("check", 60, lambda: {"bad": each({s.id: lambda s=s: ask(s.id, s.probe, body=s.body) for s in SOURCES.values()})[1]})
    return sources()


# ---------------------------------------------------------------- order book and trades

BOOK = {"binance": 1000, "bybit": 200, "okx": 400, "kraken": 500}  # levels asked on each side
_pair = re.compile(r"[A-Z0-9]{1,20}/[A-Z0-9]{1,10}(:[A-Z0-9]{1,10})?")


def _venue(venue: str, pair: str):
    from . import connectors
    venue, pair = venue.strip().lower(), pair.strip().upper()
    if venue not in connectors.VENUES or not _pair.fullmatch(pair):
        raise ValueError("Plateforme ou paire inconnue, choisis par exemple binance et BTC/USDT")
    ex, lock = connectors.exchange({"coinbase": "coinbaseexchange"}.get(venue, venue))  # same market, ten times more trades in each page
    with lock:
        _ccxt(venue, ex.load_markets)
    if pair not in ex.markets:
        raise ValueError(f"{venue} ne propose pas {pair}, choisis une autre paire")
    return venue, pair, ex, lock


def _ccxt(venue: str, call, *a, **kw):
    from ccxt.base.errors import BaseError, NetworkError
    start = time.monotonic()
    try:
        r = call(*a, **kw)
    except NetworkError as e:
        why = f"{venue} ne répond pas ({type(e).__name__}), réessaie dans un instant"
    except BaseError as e:
        why = f"{venue} refuse cette demande ({type(e).__name__})"
    else:
        _state["exchanges"].update(ok=True, error=None, at=_now(), ms=round((time.monotonic() - start) * 1000))
        return r
    _state["exchanges"].update(ok=False, error=why, failed=_now())
    raise ValueError(why)


def _coins(market: dict, price: float, amount: float) -> float:
    """Quantity in coins. Contracts are converted with their size, inverse ones with the price too."""
    if not market.get("contract"):
        return amount
    size = amount * (market.get("contractSize") or 1)
    return size / price if market.get("inverse") else size


def nice_step(price: float, share: float = 0.0002) -> float:
    """Round price step, close to 2 hundredths of a percent: 10 for Bitcoin at 50,000."""
    raw = price * share
    ten = 10 ** math.floor(math.log10(raw))
    return round(next(k for k in (1, 2, 5, 10) if k * ten >= raw * 0.999) * ten, 12)


def _tick(price: float, step: float, up: bool = False) -> float:
    n = price / step
    return round((math.ceil(n - 1e-9) if up else math.floor(n + 1e-9)) * step, 10)


def group(levels: list, step: float, up: bool) -> list[list[float]]:
    """Adds the levels of each price step. Buy orders are rounded down, sell orders up: the gap between them never shrinks."""
    out: dict[float, float] = defaultdict(float)
    for p, q, *_ in levels:
        out[_tick(p, step, up)] += q
    return [[p, out[p]] for p in sorted(out, reverse=not up)]


def _book(venue: str, pair: str, ex, lock) -> dict:
    with lock:
        b = _ccxt(venue, ex.fetch_order_book, pair, BOOK.get(venue))
    m = ex.markets[pair]
    bids, asks = ([[p, _coins(m, p, q)] for p, q, *_ in b[side] if p and q] for side in ("bids", "asks"))
    if not bids or not asks:
        raise ValueError(f"{venue} a un carnet vide pour {pair}")
    return {"bids": bids, "asks": asks}


def near_of(*books: dict) -> dict:
    """Orders waiting within 0.1, 0.25, 0.5 and 1 % of the mid price, in dollars. Each distance is read in the first book, from fine to coarse, that reaches
    it with price steps small enough to mean something. Empty when none does."""
    out: dict = {}
    for pct in (0.1, 0.25, 0.5, 1):
        out[str(pct)] = None
        for b in books:
            if not b["bids"] or not b["asks"]:
                continue
            mid = b.get("mid") or (b["bids"][0][0] + b["asks"][0][0]) / 2
            if min(1 - b["bids"][-1][0] / mid, b["asks"][-1][0] / mid - 1) < pct / 100 or b.get("step", 0) > mid * pct / 300:
                continue
            buy, sell = (sum(p * q for p, q, *_ in b[s] if abs(p / mid - 1) <= pct / 100) for s in ("bids", "asks"))
            out[str(pct)] = {"buy": buy, "sell": sell, "imbalance": (buy - sell) / (buy + sell) if buy + sell else None}
            break
    return out


def book(venue: str = "binance", pair: str = "BTC/USDT", step: float | None = None, depth: int = 40) -> dict:
    """The book right now. `imbalance` compares the buy and sell orders within 0.1, 0.25, 0.5 and 1 % of the mid price: (buy - sell) / (buy + sell),
    empty when the levels sent by the venue do not reach that far."""
    venue, pair, ex, lock = _venue(venue, pair)

    def build():
        b = _book(venue, pair, ex, lock)
        bid, ask_ = b["bids"][0][0], b["asks"][0][0]
        mid = (bid + ask_) / 2
        reach = min(1 - b["bids"][-1][0] / mid, b["asks"][-1][0] / mid - 1)
        return {"venue": venue, "pair": pair, "at": _now(), "mid": mid, "bid": bid, "ask": ask_, "spread_bp": (ask_ / bid - 1) * 1e4, "reach_pct": reach * 100, "near": near_of(b), "raw": b}
    r = kept(f"book:{venue}:{pair}", 1.5, build)
    raw = r.pop("raw")
    if step is not None and not (r["mid"] * 1e-7 <= step <= r["mid"] / 10):
        raise ValueError("Pas de prix trop petit ou trop grand pour ce marché")
    step = step or nice_step(r["mid"])
    return {**r, "step": step, "unit": pair.split("/")[0], "bids": group(raw["bids"], step, False)[:depth], "asks": group(raw["asks"], step, True)[:depth]}


class Recorder:
    """Watches one market while a screen asks for it: a photo of the book every few seconds, and each trade filed by minute, price step and side.
    The side is the one of the order that crossed the spread. The book is only known from the start on. The trades of the last quarter of an hour are read
    again when the venue serves them by page, always next to those already known, so that no minute in between is missing."""
    EVERY, KEEP, IDLE, BACK, TAPE, HOW = 2.0, 1200, 120.0, 900, 25000, "polling"

    def __init__(self, venue: str, pair: str, ex, lock, market: dict | None = None):
        self.venue, self.pair, self.ex, self.lock, self.market = venue, pair, ex, lock, ex.markets[pair] if market is None else market
        self.books: deque = deque(maxlen=self.KEEP)
        self.minutes: OrderedDict[int, dict] = OrderedDict()
        self.seen: deque = deque(maxlen=6000)
        self.known: set = set()
        self.last_id: str | None = None
        self.first_id: str | None = None
        self.tape: deque = deque(maxlen=self.TAPE)   # [ms, price, quantity, 1 bought or -1 sold], in the order received
        self.taken = 0                               # trades received since the start: the place where a screen goes on reading
        self.pages = 15                              # older pages still allowed
        self.near: dict = {}
        self.facts: dict = {}
        self.told = 0.0
        self.heard: float | None = None              # last book received
        self.delay: int | None = None
        self.since: int | None = None       # time of the first trade received
        self.latest = 0
        self.holes = 0
        self.torn: set[int] = set()         # minutes with missing trades
        self.step: float | None = None
        self.error: str | None = None
        self.asked = time.monotonic()
        self.guard = threading.Lock()
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set() and time.monotonic() - self.asked < self.IDLE:
            start = time.monotonic()
            try:
                self.turn()
                self.error = None
                self.extras()
                wait = self.EVERY
            except ValueError as e:
                self.error, wait = str(e), 10
            self.stop.wait(max(0.2, wait - (time.monotonic() - start)))

    def turn(self) -> None:
        asked = time.monotonic()
        b = _book(self.venue, self.pair, self.ex, self.lock)
        self.delay, self.heard = round((time.monotonic() - asked) * 1000), time.time()
        mid = (b["bids"][0][0] + b["asks"][0][0]) / 2
        if self.step is None:
            self.step = nice_step(mid)
        near = near_of(b)
        photo = {"at": round(time.time(), 1), "mid": mid, "bid": b["bids"][0][0], "ask": b["asks"][0][0], "low": b["bids"][-1][0], "high": b["asks"][-1][0],
                 "bids": group(b["bids"], self.step, False)[:150], "asks": group(b["asks"], self.step, True)[:150]}
        with self.guard:
            self.books.append(photo)
            self.near = near
        self.trades()

    def extras(self) -> None:
        """What makes the screen useful at once, and never stops the recording when it fails: the day's figures, and the trades from before the start."""
        if hasattr(self.ex, "fetch_ticker") and time.monotonic() - self.told > 10:
            self.told = time.monotonic()
            with contextlib.suppress(ValueError):
                with self.lock:
                    t = _ccxt(self.venue, self.ex.fetch_ticker, self.pair)
                volume = num(t.get("quoteVolume")) or (num(t.get("baseVolume")) or 0) * (num(t.get("last")) or 0) or None
                self.facts = {"day_pct": num(t.get("percentage")), "volume_usd": volume, "high": num(t.get("high")), "low": num(t.get("low"))}
        for _ in range(5):
            if self.pages <= 0 or self.since is None or self.since <= (time.time() - self.BACK) * 1000:
                break
            self.pages -= 1
            try:
                self.older()
            except ValueError:
                self.pages = 0

    def older(self) -> None:
        """One page of trades just before the oldest one known. A venue that cannot do it is left as it is."""
        ask_, first = self.ex.fetch_trades, self.first_id
        if self.venue == "binance":
            how: dict = {"params": {"fromId": max(0, int(first) - 1000)}, "limit": 1000}
        elif self.venue == "coinbase":
            how = {"params": {"after": first}, "limit": 1000}
        elif self.venue == "okx":
            how = {"params": {"method": "publicGetMarketHistoryTrades", "after": first}, "limit": 100}
        else:
            self.pages = 0
            return
        with self.lock:
            page = _ccxt(self.venue, ask_, self.pair, **how)
        old = [t for t in page if t.get("side") in ("buy", "sell") and t["price"] and t["amount"] and int(t["id"]) < int(first)]
        if not old:
            self.pages = 0
            return
        with self.guard:
            for t in sorted(old, key=lambda t: int(t["id"]), reverse=True):
                self.file(t, old=True)

    def trades(self) -> None:
        """Binance numbers its trades: the next page starts right after the last one, nothing is lost. Elsewhere the last page is read again,
        and a page without any trade already known means that some were missed: it is counted, and these minutes are never said to be complete."""
        for _ in range(20):
            by_id = self.venue == "binance" and self.last_id is not None
            with self.lock:
                page = _ccxt(self.venue, self.ex.fetch_trades, self.pair, limit=1000, **({"params": {"fromId": int(self.last_id) + 1}} if by_id else {}))
            page = sorted((t for t in page if t.get("side") in ("buy", "sell") and t["price"] and t["amount"]), key=lambda t: t["timestamp"])
            new = [t for t in page if t["id"] not in self.known]
            with self.guard:
                if self.known and not by_id and len(new) == len(page) and new:
                    self.holes += 1
                    self.torn.update(range(self.latest // 60000 * 60, new[0]["timestamp"] // 60000 * 60 + 60, 60))
                for t in new:
                    self.file(t)
            if not (by_id and len(page) >= 1000):
                break

    def file(self, t: dict, old: bool = False) -> None:
        if not old:
            if len(self.seen) == self.seen.maxlen:
                self.known.discard(self.seen[0])
            self.seen.append(t["id"])
            self.known.add(t["id"])
            if self.venue == "binance":
                self.last_id = str(max(int(self.last_id or 0), int(t["id"])))
        if old or self.first_id is None:
            self.first_id = str(t["id"])
        self.latest = max(self.latest, t["timestamp"])
        self.since = t["timestamp"] if self.since is None else min(self.since, t["timestamp"])
        m = self.minutes.setdefault(t["timestamp"] // 60000 * 60, {"buy": 0.0, "sell": 0.0, "trades": 0, "levels": {}})
        q = _coins(self.market, t["price"], t["amount"])
        self.tape.append([t["timestamp"], t["price"], q, 1 if t["side"] == "buy" else -1])
        self.taken += 1
        m[t["side"]] += q
        m["trades"] += 1
        m["levels"].setdefault(_tick(t["price"], self.step), [0.0, 0.0])[t["side"] == "sell"] += q
        while len(self.minutes) > 240:
            oldest = min(self.minutes)
            del self.minutes[oldest]
            self.torn.discard(oldest)

    def read(self, since: float, trade: int = 0) -> dict:
        """What is new since `since` for the book, and since the trade number `trade` for the tape."""
        self.asked = time.monotonic()
        with self.guard:
            now = time.time()
            bars = [{"at": k, "buy": m["buy"], "sell": m["sell"], "delta": m["buy"] - m["sell"], "trades": m["trades"],
                     "complete": bool(self.since is not None and self.since <= k * 1000 and k + 60 + self.EVERY * 2 < now and k not in self.torn),
                     "levels": [[p, *q] for p, q in sorted(m["levels"].items(), reverse=True)]} for k, m in sorted(self.minutes.items()) if k + 90 > since]
            return {"venue": self.venue, "pair": self.pair, "unit": self.pair.split("/")[0].rpartition(":")[2], "step": self.step, "every": self.EVERY, "now": round(now, 1),
                    "since": None if self.since is None else self.since / 1000, "holes": self.holes, "error": self.error,
                    "books": [b for b in self.books if b["at"] > since], "footprint": bars,
                    "trades": list(self.tape)[-fresh:] if (fresh := min(len(self.tape), self.taken - trade if 0 <= trade <= self.taken else self.taken)) else [], "trade": self.taken,
                    "near": self.near, "facts": self.facts, "how": self.HOW, "delay_ms": self.delay, "silent": None if self.heard is None else round(now - self.heard, 1)}


HYPER_WS = "wss://api.hyperliquid.xyz/ws"


def hyper_steps(mid: float) -> tuple[float, dict, float]:
    """This exchange groups its book itself, by significant figures. Returns the price step closest to the one of the other venues, how to ask for it, and
    the coarse step used to see further."""
    unit, want = 10 ** (math.floor(math.log10(mid)) - 3), nice_step(mid)
    how, step = ({"nSigFigs": 4}, unit) if want > unit * 0.51 else ({"nSigFigs": 5, "mantissa": 5}, unit / 2) if want > unit * 0.21 else ({"nSigFigs": 5, "mantissa": 2}, unit / 5)
    return round(step, 12), how, round(unit * 10, 12)


def merge(deep: list, fresh: list, up: bool) -> list:
    """Twenty levels every five seconds, and the first five twice a second: the fresh ones replace everything up to the last of them."""
    if not fresh:
        return deep
    edge = fresh[-1][0]
    return fresh + [x for x in deep if (x[0] > edge if up else x[0] < edge)]


def hyper_line():
    from websockets.sync.client import connect
    return contextlib.closing(connect(HYPER_WS, open_timeout=10, close_timeout=2, max_size=2 ** 22))


class HyperRecorder(Recorder):
    """The same recording by WebSocket: the exchange sends the book, each trade and the figures of the contract by itself. One line for each market."""
    EVERY, SILENT, HOW = 1.0, 20.0, "websocket"

    def __init__(self, coin: str, mid: float):
        super().__init__("hyperliquid", coin, None, threading.Lock(), {})
        self.step, self.how, self.coarse = hyper_steps(mid)
        self.deep, self.fresh, self.far, self.best = None, None, None, None
        self.joined = False   # trades already received on this line

    def run(self) -> None:
        wait = 1.0
        while self.wanted():
            try:
                with hyper_line() as ws:
                    self.joined = False
                    self.deep = self.fresh = self.far = self.best = None
                    self.listen(ws)
                    wait = 1.0
            except Exception as e:  # cut, refused or silent: the line is opened again, a little later each time
                self.error = f"Hyperliquid ne répond plus ({type(e).__name__}), nouvel essai en cours"
                self.stop.wait(wait)
                wait = min(20.0, wait * 2)

    def wanted(self) -> bool:
        return not self.stop.is_set() and time.monotonic() - self.asked < self.IDLE

    def listen(self, ws) -> None:
        book_ = {"type": "l2Book", "coin": self.pair}
        for q in ({**book_, **self.how}, {**book_, **self.how, "fast": True}, {**book_, "nSigFigs": 3}, *({"type": k, "coin": self.pair} for k in ("bbo", "trades", "activeAssetCtx"))):
            ws.send(json.dumps({"method": "subscribe", "subscription": q}))
        heard = pinged = time.monotonic()
        while self.wanted():
            now = time.monotonic()
            if now - pinged > 20:
                pinged = now
                ws.send('{"method":"ping"}')
            if now - heard > self.SILENT:
                raise TimeoutError
            try:
                m = json.loads(ws.recv(timeout=1))
            except TimeoutError:
                continue
            if m.get("channel") in ("l2Book", "bbo"):
                heard = now
            self.take(m)

    def take(self, m: dict) -> None:
        kind, d = m.get("channel"), m.get("data")
        if kind == "error":
            raise ValueError(str(d)[:100])
        if kind == "trades" and isinstance(d, list):
            self.receive([{"id": str(t["tid"]), "timestamp": int(t["time"]), "price": float(t["px"]), "amount": float(t["sz"]), "side": "buy" if t["side"] == "B" else "sell"}
                          for t in d if t.get("coin") == self.pair and num(t.get("px")) and num(t.get("sz"))])
        if not isinstance(d, dict) or d.get("coin") != self.pair:
            return
        if kind == "activeAssetCtx":
            x = {k: num(v) for k, v in d["ctx"].items() if not isinstance(v, list)}
            mark, oi, rate, old = (x.get(k) for k in ("markPx", "openInterest", "funding", "prevDayPx"))
            self.facts = {"day_pct": (mark / old - 1) * 100 if mark and old else None, "volume_usd": x.get("dayNtlVlm"), "oi_usd": oi * mark if oi is not None and mark else None,
                          "funding_pct": None if rate is None else rate * 100, "year_pct": None if rate is None else rate * 100 * 24 * 365, "hours": 1, "mark": mark, "oracle": x.get("oraclePx")}
        elif kind == "bbo":
            pair = [num(x["px"]) if x else None for x in d["bbo"]]
            if all(pair):
                self.best = pair
                self.on_time(d)
        elif kind == "l2Book":
            bids, asks = ([[float(x["px"]), float(x["sz"])] for x in side] for side in d["levels"])
            if not bids or not asks:
                return
            self.on_time(d)
            if all(abs(p / self.coarse - round(p / self.coarse)) < 1e-6 for p, _ in bids + asks) and len(bids) + len(asks) > 3:
                self.far = {"bids": bids, "asks": asks, "step": self.coarse}
            elif max(len(bids), len(asks)) <= 5 and self.deep:
                self.fresh = (bids, asks)
            else:
                self.deep, self.fresh = (bids, asks), None
            self.photo()

    def on_time(self, d: dict) -> None:
        self.heard = time.time()
        self.delay = max(0, round(self.heard * 1000 - d["time"]))
        self.error = None

    def photo(self) -> None:
        if not self.deep or self.books and time.time() - self.books[-1]["at"] < self.EVERY * 0.9:
            return
        bids, asks = (merge(self.deep[i], self.fresh[i] if self.fresh else [], bool(i)) for i in (0, 1))
        bid, ask_ = self.best or (bids[0][0], asks[0][0])
        mid = (bid + ask_) / 2
        shot = {"at": round(time.time(), 1), "mid": mid, "bid": bid, "ask": ask_, "low": bids[-1][0], "high": asks[-1][0], "bids": bids, "asks": asks}
        near = near_of({"bids": bids, "asks": asks, "mid": mid, "step": self.step}, *([{**self.far, "mid": mid}] if self.far else []))
        with self.guard:
            self.books.append(shot)
            self.near = near

    def receive(self, page: list[dict]) -> None:
        """A new line starts with the last trades. None of them known after a cut means that some were missed, and it is said."""
        page.sort(key=lambda t: t["timestamp"])
        new = [t for t in page if t["id"] not in self.known]
        with self.guard:
            if not self.joined and self.known and new and len(new) == len(page):
                self.holes += 1
                self.torn.update(range(self.latest // 60000 * 60, new[0]["timestamp"] // 60000 * 60 + 60, 60))
            self.joined = True
            for t in new:
                self.file(t)


_recorders: dict[tuple[str, str], tuple[Recorder, threading.Thread]] = {}
_recording = threading.Lock()


def _settle(key: tuple[str, str], make) -> Recorder:
    with _recording:
        for k in [k for k, (_, t) in _recorders.items() if not t.is_alive()]:
            del _recorders[k]
        if key not in _recorders:
            if len(_recorders) >= 3:  # the screen moved on to another market: the one nobody reads any more leaves its place
                old = min(_recorders, key=lambda k: _recorders[k][0].asked)
                if time.monotonic() - _recorders[old][0].asked < 6:
                    raise ValueError("Trois marchés sont déjà enregistrés. Ferme un écran de carnet et attends quelques secondes")
                _recorders.pop(old)[0].stop.set()
            r = make()
            t = threading.Thread(target=r.run, daemon=True, name=f"flow-{key[0]}-{key[1]}")
            _recorders[key] = (r, t)
            t.start()
        return _recorders[key][0]


def flow(venue: str = "binance", pair: str = "BTC/USDT", since: float = 0, trade: int = 0) -> dict:
    """Heatmap, footprint and tape of one market. The first call starts the recording, the next ones pass the last `now` and `trade` received and get what is new.
    It stops by itself two minutes after the last call. Three markets at most at the same time."""
    if venue.strip().lower() == "hyperliquid":
        from .feeds import hyper_coin
        coin = hyper_coin(pair)
        key = ("hyperliquid", coin)
        have = _recorders.get(key)
        mid = None if have and have[1].is_alive() else hyper_book(coin)["mid"]  # also refuses an unknown market
        return _settle(key, lambda: HyperRecorder(coin, mid or hyper_book(coin)["mid"])).read(since, trade)
    venue, pair, ex, lock = _venue(venue, pair)
    return _settle((venue, pair), lambda: Recorder(venue, pair, ex, lock)).read(since, trade)


# ---------------------------------------------------------------- perpetual contracts

FAPI, BYBIT, OKX = "https://fapi.binance.com", "https://api.bybit.com/v5/market", "https://www.okx.com/api/v5"


def _coin(coin: str) -> str:
    coin = coin.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,15}", coin):
        raise ValueError("Écris le nom court de la monnaie, par exemple BTC")
    return coin


def _bybit(path: str, **q) -> list:
    d = ask("bybit", f"{BYBIT}/{path}", {"category": "linear", **q}).json()
    rows = (d.get("result") or {}).get("list") or []
    if d.get("retCode") or not rows:
        raise ValueError("Bybit ne propose pas ce contrat")
    return rows


def _okx(path: str, **q) -> list:
    d = ask("okx", f"{OKX}/{path}", q).json()
    if d.get("code") != "0" or not d.get("data"):
        raise ValueError("OKX ne propose pas ce contrat")
    return d["data"]


def _perp(venue: str, mark, index, rate, hours, next_at, oi, ratio) -> dict:
    """`rate` is what the buyers pay the sellers at each funding, `year_pct` the same rate kept for a year, `long_pct` the share of accounts that are long."""
    mark, index, rate, oi, ratio = map(num, (mark, index, rate, oi, ratio))
    return {"venue": venue, "mark": mark, "index": index, "basis_bp": (mark / index - 1) * 1e4 if mark and index else None,
            "funding_pct": None if rate is None else rate * 100, "hours": hours, "year_pct": None if rate is None or not hours else rate * 100 * 24 / hours * 365,
            "next": _iso(int(next_at)) if num(next_at) else None, "oi": oi, "oi_usd": oi * mark if oi is not None and mark else None, "long_pct": None if ratio is None else 100 * ratio / (1 + ratio)}


def _binance_perp(coin: str) -> dict:
    s = {"symbol": f"{coin}USDT"}
    p = ask("binance", f"{FAPI}/fapi/v1/premiumIndex", s).json()
    oi = ask("binance", f"{FAPI}/fapi/v1/openInterest", s).json()
    ls = ask("binance", f"{FAPI}/futures/data/globalLongShortAccountRatio", {**s, "period": "5m", "limit": 1}).json()
    terms = kept("funding-hours", 86400, lambda: {"rows": {r["symbol"]: r["fundingIntervalHours"] for r in ask("binance", f"{FAPI}/fapi/v1/fundingInfo").json()}})["rows"]
    return _perp("Binance", p["markPrice"], p["indexPrice"], p["lastFundingRate"], terms.get(s["symbol"], 8), p["nextFundingTime"], oi["openInterest"], ls[0]["longShortRatio"] if ls else None)


def _bybit_perp(coin: str) -> dict:
    t = _bybit("tickers", symbol=f"{coin}USDT")[0]
    r = _bybit("account-ratio", symbol=f"{coin}USDT", period="5min", limit=1)[0]
    # `openInterest` counts both sides of each contract at Bybit, `singleOpenInterest` only one, like the others
    return _perp("Bybit", t["markPrice"], t["indexPrice"], t["fundingRate"], num(t.get("fundingIntervalHour")) or 8, t["nextFundingTime"], t.get("singleOpenInterest"),
                 num(r["buyRatio"]) / num(r["sellRatio"]))


def _okx_perp(coin: str) -> dict:
    inst = {"instType": "SWAP", "instId": f"{coin}-USDT-SWAP"}
    f = _okx("public/funding-rate", instId=inst["instId"])[0]
    mark, index = _okx("public/mark-price", **inst)[0]["markPx"], _okx("market/index-tickers", instId=f"{coin}-USDT")[0]["idxPx"]
    hours = (int(f["nextFundingTime"]) - int(f["fundingTime"])) / 3.6e6 if f.get("nextFundingTime") else 8
    ratio = _okx("rubik/stat/contracts/long-short-account-ratio", ccy=coin, period="5m")[0][1]
    return _perp("OKX", mark, index, f["fundingRate"], hours, f["fundingTime"], _okx("public/open-interest", **inst)[0]["oiCcy"], ratio)


HYPER = "https://api.hyperliquid.xyz/info"
HYPER_FAMILY = {"indices": "indices", "commodities": "energy", "fx": "forex", "stocks": "stocks", "crypto": "crypto"}
METALS = {"GOLD", "SILVER", "COPPER", "PLATINUM", "PALLADIUM", "ALUMINIUM"}


def _hyper(**body):
    try:
        return ask("hyperliquid", HYPER, body=body).json()
    except ValueError as e:
        raise ValueError(f"Hyperliquid ne connaît pas {body['coin']}. Choisis le marché dans la liste." if "500" in str(e) and "coin" in body else str(e)) from None


def hyper_perps() -> dict:
    """Every open perpetual of Hyperliquid: its own, and those opened on it by others (the `place`), which follow indices, shares, metals or oil.
    `funding_pct` is paid every hour by the buyers to the sellers, `year_pct` is the same rate kept for a year. Open positions count one side."""
    def places():
        found = [(d["name"], d["fullName"]) for d in _hyper(type="perpDexs") if d]
        return {"places": found, "kinds": {c: HYPER_FAMILY.get(k.lower(), "other") for c, k in _hyper(type="perpCategories")}}

    def build():
        known = kept("hyper-places", 6 * 3600, places)
        good, bad = each({dex: lambda dex=dex: _hyper(type="metaAndAssetCtxs", dex=dex) for dex in ("", *(d for d, _ in known["places"]))})
        if "" not in good:
            raise ValueError(next(iter(bad.values())))
        names, rows = dict(known["places"]), []
        for dex, (meta, now) in good.items():
            for u, x in zip(meta["universe"], now, strict=True):
                if u.get("isDelisted"):
                    continue
                coin, base, rate = u["name"], u["name"].rpartition(":")[2], num(x["funding"])
                mark, oi = num(x["markPx"]), num(x["openInterest"])
                kind = "metals" if base in METALS else known["kinds"].get(coin, "crypto" if not dex else "other")
                rows.append({"coin": coin, "kind": kind, "place": names.get(dex, "Hyperliquid"), "mark": mark, "oracle": num(x["oraclePx"]),
                             "day_pct": (mark / p - 1) * 100 if mark and (p := num(x["prevDayPx"])) else None,
                             "funding_pct": None if rate is None else rate * 100, "year_pct": None if rate is None else rate * 100 * 24 * 365, "oi": oi,
                             "oi_usd": oi * mark if oi is not None and mark else None,
                             "volume_usd": num(x["dayNtlVlm"]), "leverage": u.get("maxLeverage")})
        return {"at": _now(), "source": "Hyperliquid", "perps": sorted(rows, key=lambda r: -(r["volume_usd"] or 0)), "missing": list(bad.values())}
    return kept("hyper-perps", 30, build)


def hyper_funding(coin: str, days: int = 7) -> dict:
    """One rate an hour, stamped with the moment it was paid. The exchange sends 500 at a time."""
    from .feeds import hyper_coin
    coin, days = hyper_coin(coin), max(1, min(int(days), 90))

    def build():
        rows, start = [], int((time.time() - days * 86400) * 1000)
        while True:
            page = _hyper(type="fundingHistory", coin=coin, startTime=start)
            rows += [[r["time"] // 1000, num(r["fundingRate"]) * 100] for r in page]
            if len(page) < 500:
                break
            start = page[-1]["time"] + 1
        if not rows:
            raise ValueError(f"Hyperliquid n'a aucun financement pour {coin}")
        return {"coin": coin, "at": _now(), "time": [r[0] for r in rows], "pct": [r[1] for r in rows], "year_pct": sum(r[1] for r in rows) / len(rows) * 24 * 365}
    return kept(f"hyper-funding:{coin}:{days}", 600, build)


def hyper_book(coin: str, wide: bool = False) -> dict:
    """Twenty price levels on each side, all that this exchange sends. `wide` groups the prices at four figures, to see further."""
    from .feeds import hyper_coin
    coin = hyper_coin(coin)

    def build():
        b = _hyper(type="l2Book", coin=coin, **({"nSigFigs": 4} if wide else {}))
        bids, asks = ([[num(x["px"]), num(x["sz"]), x["n"]] for x in side] for side in b["levels"])
        if not bids or not asks:
            raise ValueError(f"Le carnet de {coin} est vide en ce moment")
        buy, sell = (sum(p * q for p, q, _ in side) for side in (bids, asks))
        return {"venue": "hyperliquid", "coin": coin, "at": _iso(b["time"]), "mid": (bids[0][0] + asks[0][0]) / 2, "spread_bp": (asks[0][0] / bids[0][0] - 1) * 1e4, "bids": bids, "asks": asks,
                "imbalance": (buy - sell) / (buy + sell)}
    return kept(f"hyper-book:{coin}:{wide}", 1.5, build)


def _hyper_perp(coin: str) -> dict:
    r = next((r for r in hyper_perps()["perps"] if r["coin"] == coin), None)
    if r is None:
        raise ValueError("Hyperliquid ne propose pas ce contrat")
    return _perp("Hyperliquid", r["mark"], r["oracle"], None if r["funding_pct"] is None else r["funding_pct"] / 100, 1, None, r["oi"], None)


def _liquidations(coin: str) -> list[dict]:
    """Positions closed by force at OKX, the only large venue that still publishes them on request. Each side is the one of the trader who was closed."""
    size = num(_okx("public/instruments", instType="SWAP", instId=f"{coin}-USDT-SWAP")[0]["ctVal"])
    rows = [d for g in _okx("public/liquidation-orders", instType="SWAP", instFamily=f"{coin}-USDT", state="filled", limit=100) for d in g["details"]]
    out = [{"at": _iso(int(d["ts"])), "side": "long" if d["side"] == "sell" else "short", "price": num(d["bkPx"]), "size": num(d["sz"]) * size,
            "usd": num(d["sz"]) * size * num(d["bkPx"])} for d in rows]
    return sorted(out, key=lambda x: x["at"], reverse=True)


def derivatives(coin: str = "BTC") -> dict:
    """Perpetual contracts in dollars of four large venues. The average funding is weighted by the open positions."""
    coin = _coin(coin)

    def build():
        good, bad = each({"binance": lambda: _binance_perp(coin), "bybit": lambda: _bybit_perp(coin), "okx": lambda: _okx_perp(coin), "hyperliquid": lambda: _hyper_perp(coin),
                          "liquidations": lambda: _liquidations(coin)})
        liq = good.pop("liquidations", None)
        if not good:
            raise ValueError(next((v for k, v in bad.items() if k != "liquidations"), f"Aucun contrat trouvé pour {coin}"))
        rows = list(good.values())
        w = [r for r in rows if r["oi_usd"] and r["year_pct"] is not None]
        total = sum(r["oi_usd"] for r in w)
        return {"coin": coin, "at": _now(), "venues": rows, "oi_usd": total or None, "year_pct": sum(r["oi_usd"] * r["year_pct"] for r in w) / total if total else None, "liquidations": liq,
                "liquidations_from": "OKX", "missing": list(bad.values())}
    return kept(f"perp:{coin}", 20, build)


def _metrics_day(symbol: str, day) -> list[list]:
    """One day of the archive, a line every five minutes, thinned to one an hour."""
    name = f"{symbol}-metrics-{day:%Y-%m-%d}"
    raw = on_disk(f"metrics/{name}.zip", lambda: ask("binance_archive", f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{name}.zip").content)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "ascii")))
    return [[int(datetime.fromisoformat(r["create_time"]).replace(tzinfo=UTC).timestamp()), num(r["sum_open_interest"]), num(r["sum_open_interest_value"]), num(r["count_long_short_ratio"]),
             num(r["sum_taker_long_short_vol_ratio"])] for r in rows if r["create_time"][14:16] == "00"]


def derivatives_history(coin: str = "BTC", days: int = 20) -> dict:
    """Binance only, one point an hour, each stamped with the moment it was published: never usable on an earlier candle.
    Up to 20 days come from the live service, more from the daily archive, which stops yesterday."""
    coin = _coin(coin)
    days = max(1, min(int(days), 365))
    symbol = f"{coin}USDT"

    def build():
        funding, start = [], int((time.time() - days * 86400) * 1000)
        while True:
            page = ask("binance", f"{FAPI}/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1000, "startTime": start}).json()
            funding += [[r["fundingTime"] // 1000, num(r["fundingRate"]) * 100] for r in page]
            if len(page) < 1000:
                break
            start = page[-1]["fundingTime"] + 1
        if days <= 20:
            q = {"symbol": symbol, "period": "1h", "limit": days * 24}
            got = {}
            for k, path in (("oi", "openInterestHist"), ("ls", "globalLongShortAccountRatio"), ("taker", "takerlongshortRatio")):
                got[k] = {r["timestamp"] // 1000: r for r in ask("binance", f"{FAPI}/futures/data/{path}", q).json()}
            # the taker ratio is stamped with the start of its hour, and known only at its end
            rows = [[t, num(r["sumOpenInterest"]), num(r["sumOpenInterestValue"]), num(got["ls"].get(t, {}).get("longShortRatio")), num(got["taker"].get(t - 3600, {}).get("buySellRatio"))]
                    for t, r in sorted(got["oi"].items())]
            holes = 0
        else:
            today = datetime.now(UTC).date()
            wanted = [today - timedelta(days=i) for i in range(days, 0, -1)]
            good, bad = each({str(d): lambda d=d: _metrics_day(symbol, d) for d in wanted})
            holes = len(bad)
            rows = sorted(r for g in good.values() for r in g)
        if not rows:
            raise ValueError(f"Aucun historique pour {coin} chez Binance")
        t, oi, usd, ls, taker = map(list, zip(*rows, strict=True))
        return {"coin": coin, "venue": "Binance", "from": "archive" if days > 20 else "direct", "missing_days": holes,
                "time": t, "oi": oi, "oi_usd": usd, "long_pct": [None if x is None else 100 * x / (1 + x) for x in ls], "taker_ratio": taker,
                "taker_window": "5 min" if days > 20 else "1 h", "funding": {"time": [f[0] for f in funding], "pct": [f[1] for f in funding]}}
    return kept(f"perp-history:{coin}:{days}", 300 if days <= 20 else 6 * 3600, build)


# ---------------------------------------------------------------- crypto options

def max_pain(calls: dict[float, float], puts: dict[float, float]) -> float | None:
    """Price among the strikes at which the open options would pay their holders the least. A description of the positions, not a forecast."""
    strikes = sorted({*calls, *puts})
    if not strikes:
        return None
    return min(strikes, key=lambda s: sum(q * max(0, s - k) for k, q in calls.items()) + sum(q * max(0, k - s) for k, q in puts.items()))


def options(coin: str = "BTC", expiry: str | None = None) -> dict:
    """Deribit, the options paid in the coin itself. Prices are published in coins, given here in dollars with the forward price of each expiry."""
    coin = _coin(coin)
    if coin not in ("BTC", "ETH"):
        raise ValueError("Les options gratuites couvrent BTC et ETH")

    def build():
        d = ask("deribit", "https://www.deribit.com/api/v2/public/get_book_summary_by_currency", {"currency": coin, "kind": "option"}).json()
        dates: dict[str, dict] = {}
        for r in d.get("result") or []:
            m = re.fullmatch(rf"{coin}-(\d{{1,2}}[A-Z]{{3}}\d{{2}})-(\d+)-([CP])", r["instrument_name"])
            if not m:
                continue
            day = datetime.strptime(m[1], "%d%b%y").date().isoformat()
            e = dates.setdefault(day, {"forward": num(r.get("underlying_price")), "strikes": {}})
            usd = e["forward"] or 0
            e["strikes"].setdefault(int(m[2]), {})["call" if m[3] == "C" else "put"] = {
                **{k: None if num(r.get(f)) is None else num(r[f]) * usd for k, f in (("bid", "bid_price"), ("ask", "ask_price"), ("mark", "mark_price"))},
                "iv": num(r.get("mark_iv")), "oi": num(r.get("open_interest")) or 0, "volume": num(r.get("volume")) or 0}
        if not dates:
            raise ValueError("Deribit n'a envoyé aucune option")
        return {"coin": coin, "at": _now(), "dates": dates}
    r = kept(f"options:{coin}", 60, build)
    dates, table = r.pop("dates"), []
    for day in sorted(dates):
        e = dates[day]
        oi = {side: {k: v[side]["oi"] for k, v in e["strikes"].items() if side in v} for side in ("call", "put")}
        near = sorted(e["strikes"], key=lambda k: abs(k - (e["forward"] or 0)))[:1]
        ivs = [x["iv"] for k in near for x in e["strikes"][k].values() if x["iv"]]
        c, p = sum(oi["call"].values()), sum(oi["put"].values())
        table.append({"expiry": day, "forward": e["forward"], "calls": c, "puts": p, "put_call": p / c if c else None,
                      "iv": sum(ivs) / len(ivs) if ivs else None, "max_pain": max_pain(oi["call"], oi["put"])})
    if expiry is None:
        expiry = max(table, key=lambda x: x["calls"] + x["puts"])["expiry"]
    if expiry not in dates:
        raise ValueError("Cette échéance n'existe pas, choisis-la dans la liste")
    return {**r, "source": "Deribit", "expiries": table, "expiry": expiry, "chain": [{"strike": k, "call": v.get("call"), "put": v.get("put")} for k, v in sorted(dates[expiry]["strikes"].items())]}


# ---------------------------------------------------------------- on-chain figures

CHAIN = {"PriceUSD": "Prix en dollars", "AdrActCnt": "Adresses actives", "TxCnt": "Transactions", "CapMVRVCur": "Prix rapporté au prix d'achat moyen (MVRV)",
         "FeeTotNtv": "Frais payés, en monnaie", "HashRate": "Puissance de minage"}


def onchain(coin: str = "BTC", days: int = 365) -> dict:
    """Daily figures. A day is published once finished: the value stamped D is only known on D+1."""
    coin, days = _coin(coin), max(30, min(int(days), 3650))

    def chain():
        base = "https://community-api.coinmetrics.io/v4"
        cat = ask("coinmetrics", f"{base}/catalog-v2/asset-metrics", {"assets": coin.lower()}).json()["data"]
        has = {m["metric"] for a in cat for m in a["metrics"] if any(f["frequency"] == "1d" for f in m["frequencies"])}
        names = [m for m in CHAIN if m in has]
        if not names:
            raise ValueError(f"Coin Metrics n'a rien sur {coin} dans son offre gratuite")
        rows = ask("coinmetrics", f"{base}/timeseries/asset-metrics", {"assets": coin.lower(), "metrics": ",".join(names), "frequency": "1d", "page_size": 10000,
                                                                  "start_time": f"{datetime.now(UTC) - timedelta(days=days):%Y-%m-%d}"}).json()["data"]
        return {"time": [r["time"][:10] for r in rows], "series": {m: {"label": CHAIN[m], "values": [num(r.get(m)) for r in rows]} for m in names}}

    def stable():
        rows = ask("defillama", "https://stablecoins.llama.fi/stablecoincharts/all", timeout=40).json()[-days:]
        return {"time": [f"{datetime.fromtimestamp(int(r['date']), UTC):%Y-%m-%d}" for r in rows], "usd": [num((r.get("totalCirculatingUSD") or {}).get("peggedUSD")) for r in rows]}

    def locked():
        rows = ask("defillama", "https://api.llama.fi/v2/historicalChainTvl", timeout=40).json()[-days:]
        return {"time": [f"{datetime.fromtimestamp(r['date'], UTC):%Y-%m-%d}" for r in rows], "usd": [num(r["tvl"]) for r in rows]}

    def fear():
        rows = ask("feargreed", "https://api.alternative.me/fng/", {"limit": days}).json()["data"][::-1]
        return {"time": [f"{datetime.fromtimestamp(int(r['timestamp']), UTC):%Y-%m-%d}" for r in rows], "values": [num(r["value"]) for r in rows], "credit": "Alternative.me"}

    def build():
        good, bad = each({"coinmetrics": chain, "stablecoins": stable, "locked": locked, "fear_greed": fear})
        if not good:
            raise ValueError(next(iter(bad.values())))
        return {"coin": coin, "at": _now(), **{k: good.get(k) for k in ("stablecoins", "locked", "fear_greed")}, "chain": good.get("coinmetrics"), "missing": list(bad.values())}
    return kept(f"chain:{coin}:{days}", 3 * 3600, build)


# ---------------------------------------------------------------- official news

def _date(text: str | None) -> str | None:
    if not text or not (text := text.strip()):
        return None
    try:
        d = parsedate_to_datetime(text)
    except (ValueError, TypeError, IndexError):
        try:
            d = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).astimezone(UTC).isoformat(timespec="seconds")


def parse_feed(raw: bytes, base: str = "") -> list[dict]:
    """Titles, dates and links of an RSS 2.0 or 1.0 file. Declarations are refused, and only web links are kept."""
    if b"<!ENTITY" in raw[:20000] or b"<!DOCTYPE" in raw[:2000]:
        raise ValueError("Fil d'actualité illisible")
    try:
        root = ET.fromstring(raw.lstrip(b"\xef\xbb\xbf \r\n\t"))
    except ET.ParseError:
        raise ValueError("Fil d'actualité illisible") from None
    out = []
    for item in root.iter():
        if item.tag.split("}")[-1] != "item":
            continue
        f: dict[str, str] = {}
        for x in item:
            f.setdefault(x.tag.split("}")[-1], (x.text or "").strip())
        title, link = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", f.get("title", ""))), urljoin(base, f.get("link", ""))
        if title and re.match(r"https?://", link):
            out.append({"title": title[:300], "link": link, "at": _date(f.get("pubDate") or f.get("date"))})
    return out


def news(only: str = "", limit: int = 60) -> dict:
    """Latest official statements, newest first. Titles and links only: the text is read on the site of the institution. An undated title comes last."""
    names = [x for x in (s.strip() for s in only.split(",")) if x] or list(NEWS)
    if any(n not in NEWS for n in names):
        raise ValueError("Source d'actualité inconnue, choisis-la dans la liste")

    def one(name):
        return lambda: kept(f"news:{name}", 600, lambda: {"items": parse_feed(ask(name, NEWS[name][2]).content, NEWS[name][2])[:60]})
    good, bad = each({n: one(n) for n in names})
    items = [{"source": n, "label": NEWS[n][0], "zone": NEWS[n][1], **i} for n, r in good.items() for i in r["items"]]
    now = _now()
    items = sorted((i for i in items if not i["at"] or i["at"] <= now), key=lambda i: i["at"] or "", reverse=True)
    return {"at": now, "items": items[:max(1, min(limit, 300))], "sources": [{"id": k, "label": v[0], "zone": v[1]} for k, v in NEWS.items()],
            "missing": [*bad.values(), *(r["error"] for r in good.values() if r.get("stale"))]}


# ---------------------------------------------------------------- insider trades

CODES = {"P": "Achat en bourse", "S": "Vente en bourse", "A": "Actions attribuées", "M": "Options exercées", "F": "Actions retenues pour l'impôt", "G": "Don", "D": "Rendu à la société",
         "C": "Conversion", "X": "Options exercées", "J": "Autre", "W": "Héritage", "I": "Plan d'épargne", "U": "Offre publique"}
SEC_FILES = "https://www.sec.gov/Archives/edgar/data"


def _companies() -> dict:
    def build():
        rows = ask("sec", "https://www.sec.gov/files/company_tickers.json").json().values()
        out: dict = {}
        for r in rows:
            out.setdefault(r["ticker"].upper(), [int(r["cik_str"]), r["title"]])
        return {"rows": out}
    return kept("sec-tickers", 7 * 86400, build)["rows"]


def parse_form4(raw: bytes) -> dict:
    """Trades in the shares themselves. Rights and options are left out: their price is not one of the market."""
    root = ET.fromstring(raw)

    def text(node, path):
        x = node.find(path)
        return x.text.strip() if x is not None and x.text else None
    owners = []
    for o in root.iter("reportingOwner"):
        rel = o.find("reportingOwnerRelationship")
        flags = {k: rel is not None and (text(rel, k) or "").lower() in ("1", "true") for k in ("isDirector", "isOfficer", "isTenPercentOwner")}
        title = text(rel, "officerTitle") if rel is not None else None
        role = title if flags["isOfficer"] and title else "Administrateur" if flags["isDirector"] else "Actionnaire à plus de 10 %" if flags["isTenPercentOwner"] else "Autre"
        owners.append((text(o, "reportingOwnerId/rptOwnerName") or "?", role))
    rows = []
    for t in root.iter("nonDerivativeTransaction"):
        shares, price = num(text(t, "transactionAmounts/transactionShares/value")), num(text(t, "transactionAmounts/transactionPricePerShare/value"))
        rows.append({"date": (text(t, "transactionDate/value") or "")[:10], "code": text(t, "transactionCoding/transactionCode") or "?", "shares": shares, "price": price,
                     "value": shares * price if shares and price else None, "gained": text(t, "transactionAmounts/transactionAcquiredDisposedCode/value") == "A",
                     "after": num(text(t, "postTransactionAmounts/sharesOwnedFollowingTransaction/value"))})
    return {"person": " et ".join(o[0] for o in owners[:2]), "role": owners[0][1] if owners else "Autre", "planned": (text(root, "aff10b5One") or "").lower() in ("1", "true"), "rows": rows}


def insiders(ticker: str = "AAPL", forms: int = 20) -> dict:
    """Trades declared by the directors, officers and large holders of a US company. `known` is when the SEC published the form: before it, nobody had the information.
    The totals only count real purchases and sales on the market (codes P and S), over the forms read, whose period is given."""
    ticker, forms = ticker.strip().upper().replace(".", "-"), max(1, min(int(forms), 60))
    if not re.fullmatch(r"[A-Z0-9-]{1,10}", ticker):
        raise ValueError("Écris le symbole d'une action américaine, par exemple AAPL")

    def build():
        found = _companies().get(ticker)
        if not found:
            raise ValueError(f"La SEC ne connaît pas {ticker}, écris le symbole d'une action américaine")
        cik, title = found
        r = ask("sec", f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
        rows, unread = [], 0
        picked = [i for i, f in enumerate(r["form"]) if f == "4"][:forms]
        for i in picked:
            number, doc = r["accessionNumber"][i].replace("-", ""), r["primaryDocument"][i].split("/")[-1]
            url = f"{SEC_FILES}/{cik}/{number}/{doc}"
            try:
                f = parse_form4(on_disk(f"form4/{number}.xml", lambda url=url: ask("sec", url).content))
            except (ValueError, ET.ParseError):
                unread += 1
                continue
            known = datetime.fromisoformat(r["acceptanceDateTime"][i].replace("Z", "+00:00")).astimezone(UTC).isoformat(timespec="seconds")
            rows += [{"known": known, "person": f["person"], "role": f["role"], "planned": f["planned"], "label": CODES.get(x["code"], "Autre"), **x, "link": url} for x in f["rows"]]
        if picked and unread == len(picked):
            raise ValueError("SEC EDGAR refuse la lecture des formulaires pour le moment, réessaie plus tard")
        sums = {k: {"trades": len(s), "people": len({x["person"] for x in s}), "usd": sum(x["value"] or 0 for x in s)} for k, code in (("buys", "P"), ("sells", "S"))
                for s in [[x for x in rows if x["code"] == code]]}
        return {"ticker": ticker, "company": title, "at": _now(), "forms": len(picked), "unread": unread, "first": r["filingDate"][picked[-1]] if picked else None, "trades": rows, **sums}
    return kept(f"insiders:{ticker}:{forms}", 1800, build)
