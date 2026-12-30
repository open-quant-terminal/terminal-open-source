"""Option levels: gamma exposure by strike, walls, the price where it changes sign, max pain, expected move.

Formulas, for one option of strike K, forward F, discount D = exp(-rT), volatility v, T in years of 365 days:
  d1     = (ln(F/K) + v²T/2) / (v√T)
  gamma  = D·(F/S)·φ(d1) / (S·v·√T), the same for a call and a put of the same strike (put-call parity)
  GEX    = gamma · open interest · size of a contract · S² · 1 %, in dollars of hedging for a move of 1 %
  net    = GEX of the calls - GEX of the puts. The sign is an ASSUMPTION, see `ASSUMPTION`: nobody publishes who holds what
  flip   = the price where the net crosses zero, every gamma being computed again at each price of a grid, volatility kept by strike
  walls  = the strikes with the most call gamma, and with the most put gamma
Volatility comes from the mid of the quotes, by inverting Black's formula on the option out of the money of each strike.
Options on ETFs and shares are American: out of the money the difference is small.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import connectors, data, library, openfeeds
from .common import forming

YEAR = 365 * 86400.0
NY = ZoneInfo("America/New_York")
ASSUMPTION = ("On suppose que les teneurs de marché ont acheté les calls et vendu les puts des clients. Personne ne publie leur vraie position, "
              "le signe est donc une hypothèse. Les strikes et les positions ouvertes, eux, sont des chiffres publiés.")
BUCKETS = {"0dte": ("Aujourd'hui", 0), "week": ("7 jours", 7), "month": ("31 jours", 31), "all": ("Toutes", 10_000)}
# asset -> (chain at Yahoo, its price at Yahoo). Shares and ETFs use their own name.
CHAINS = {"sp500": ("^SPX", "^GSPC"), "nasdaq": ("QQQ", "QQQ"), "dow": ("DIA", "DIA"), "russell": ("IWM", "IWM"), "gold": ("GLD", "GLD"), "silver": ("SLV", "SLV"), "oil": ("USO", "USO")}
COINS = {"btc": "BTC", "eth": "ETH", "sol": "SOL", "xrp": "XRP", "hype": "HYPE", "avax": "AVAX", "trx": "TRX"}
DAY = r"(\d{1,2})([A-Z]{3})(\d{2})"


# ---------------------------------------------------------------- formulas

def black(call, f, k, t, v, d=1.0):
    """Price of a European option on its forward (Black, 1976)."""
    s = v * np.sqrt(t)
    d1 = np.log(f / k) / s + s / 2
    c = d * (f * ndtr(d1) - k * ndtr(d1 - s))
    return np.where(call, c, c - d * (f - k))


def vol(price, call, f, k, t, d=1.0) -> np.ndarray:
    """Volatility that gives this price, by bisection between 0.1 % and 1000 %. Empty when the price is under its intrinsic value, or above every possible one."""
    price, f, k, t = (np.asarray(x, float) for x in np.broadcast_arrays(price, f, k, t))
    lo, hi = np.full(price.shape, 1e-3), np.full(price.shape, 10.0)
    fits = (black(call, f, k, t, lo, d) < price) & (black(call, f, k, t, hi, d) > price)
    for _ in range(50):
        mid = (lo + hi) / 2
        low = black(call, f, k, t, mid, d) < price
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.where(fits, (lo + hi) / 2, np.nan)


def gamma(s, f, k, t, v, d=1.0):
    """Second derivative of the price of the option, by the price of the underlying."""
    w = v * np.sqrt(t)
    d1 = np.log(f / k) / w + w / 2
    return d * (f / s) * np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi) / (s * w)


def exposure(c: pd.DataFrame, s: float) -> np.ndarray:
    """Dollars to trade for a move of 1 %, for each row (strike, carry = forward/spot, t, iv, disc, units). Always positive, the side gives the sign."""
    return (gamma(s, s * c["carry"].to_numpy(), c["strike"].to_numpy(), c["t"].to_numpy(), c["iv"].to_numpy(), c["disc"].to_numpy()) * c["units"].to_numpy() * s * s * 0.01)


def net_at(c: pd.DataFrame, prices: np.ndarray) -> np.ndarray:
    side = np.where(c["call"], 1.0, -1.0)
    return np.array([float((exposure(c, p) * side).sum()) for p in prices])


def flip(c: pd.DataFrame, s: float, width: float) -> tuple[float | None, np.ndarray, np.ndarray]:
    """The change of sign closest to the price, inside ± width. None when the net keeps one sign."""
    grid = s * np.linspace(1 - width, 1 + width, 161)
    net = net_at(c, grid)
    i = np.flatnonzero(np.sign(net[:-1]) * np.sign(net[1:]) < 0)
    if not len(i):
        return None, grid, net
    cross = grid[i] - net[i] * (grid[i + 1] - grid[i]) / (net[i + 1] - net[i])
    return float(cross[np.argmin(np.abs(cross - s))]), grid, net


# ---------------------------------------------------------------- chains

def _rate() -> float:
    """Three-month American rate, once a day. 4 % when it does not answer: over a few weeks this changes the gamma by less than 1 %."""
    def build():
        try:
            return {"r": float(connectors.yahoo("^IRX", "1d", 5)["close"].iloc[-1]) / 100}
        except (ValueError, KeyError, IndexError, OSError):
            return {"r": 0.04}
    return openfeeds.kept("gex-rate", 86400, build)["r"]


def _smile(k: np.ndarray, call: np.ndarray, price: np.ndarray, f: float, t: float, d: float) -> np.ndarray:
    """One volatility by strike, taken from the option out of the money, interpolated between strikes where there is no usable quote."""
    out = np.where(call, k >= f, k <= f) & (price > 0)
    v = np.full(len(k), np.nan)
    v[out] = vol(price[out], call[out], f, k[out], t, d)
    good = np.isfinite(v) & (v > 0.02) & (v < 6)
    if good.sum() < 3:
        return np.full(len(k), np.nan)
    order = np.argsort(k[good])
    return np.interp(k, k[good][order], v[good][order])


def _yahoo(sym: str) -> dict:
    import yfinance as yf

    def build():
        try:
            tk = yf.Ticker(sym)
            days = list(tk.options or [])
        except Exception as e:  # the library raises its own errors
            raise ValueError(f"Yahoo ne répond pas pour les options de {sym} ({type(e).__name__}). Réessaie dans une minute.") from None
        if not days:
            raise ValueError(f"Yahoo n'a pas d'options sur {sym}.")
        near = [d for d in days if d <= f"{datetime.now(NY) + timedelta(days=45):%Y-%m-%d}"][:24]
        days = near + [d for d in days if d not in near][:30 - len(near)]

        def one(day):
            for wait in (1, 3, 0):
                try:
                    return day, tk.option_chain(day)
                except Exception:
                    time.sleep(wait)
            return day, None
        with ThreadPoolExecutor(4) as pool:
            got = [(day, x) for day, x in pool.map(one, days) if x is not None]
        if not got:
            raise ValueError("Yahoo refuse les options pour le moment. Réessaie dans quelques minutes.")
        about = got[0][1].underlying or {}
        spot, now, r = openfeeds.num(about.get("regularMarketPrice")), datetime.now(UTC), _rate()
        if not spot:
            raise ValueError(f"Yahoo n'a pas de prix pour {sym}.")
        parts, lasts = [], 0
        for day, x in got:
            two = pd.concat([x.calls.assign(call=True), x.puts.assign(call=False)], ignore_index=True)
            morning = two["contractSymbol"].str.match(r"^SPX\d") if sym == "^SPX" else pd.Series(False, index=two.index)
            for early, g in two.groupby(morning.to_numpy()):
                end = datetime.strptime(day, "%Y-%m-%d").replace(hour=9 if early else 16, minute=30 if early else 0, tzinfo=NY)
                t = (end - now).total_seconds() / YEAR
                if t <= 0 or len(g) < 6:
                    continue
                bid, ask, last = (pd.to_numeric(g[c], errors="coerce").fillna(0).to_numpy(float) for c in ("bid", "ask", "lastPrice"))
                quoted = (bid > 0) & (ask >= bid)
                lasts += int((~quoted).sum())
                price, d = np.where(quoted, (bid + ask) / 2, last), np.exp(-r * t)
                g = g.assign(price=price, quoted=quoted)
                both = g.pivot_table(index="strike", columns="call", values="price", aggfunc="first")
                fwd = spot * np.exp(r * t)
                if {True, False} <= set(both.columns):  # parity: C - P = D·(F - K), read on the strikes around the price
                    b = both.dropna()
                    b = b[(b > 0).all(axis=1)]
                    b = b.iloc[np.argsort(np.abs(b.index.to_numpy() - spot))[:6]]
                    f = np.median(b.index.to_numpy() + (b[True] - b[False]).to_numpy() / d) if len(b) else fwd
                    fwd = float(f) if abs(f / spot - 1) < 0.03 + 0.1 * t else fwd
                k = g["strike"].to_numpy(float)
                parts.append(pd.DataFrame({"expiry": day, "t": t, "strike": k, "call": g["call"].to_numpy(), "price": price, "carry": fwd / spot, "disc": d,
                                           "iv": _smile(k, g["call"].to_numpy(), price, fwd, t, d), "units": pd.to_numeric(g["openInterest"], errors="coerce").fillna(0).to_numpy(float) * 100}))
        if not parts:
            raise ValueError(f"Aucune option utilisable sur {sym} en ce moment.")
        c = pd.concat(parts, ignore_index=True)
        late = openfeeds.num(about.get("exchangeDataDelayedBy")) or 0
        at = about.get("regularMarketTime")
        return {"chain": c.dropna(subset=["iv"]), "spot": spot, "at": now, "spot_at": datetime.fromtimestamp(at, UTC) if isinstance(at, (int, float)) else now,
                "source": "Yahoo Finance", "delay": f"Prix avec {late:g} min de retard. Positions ouvertes de la veille." if late else "Positions ouvertes de la veille.",
                "unquoted": lasts / max(1, sum(len(x.calls) + len(x.puts) for _, x in got)), "missing": len(days) - len(got)}
    return openfeeds.kept(f"gex:{sym}", 600, build)


def _deribit(coin: str) -> dict:
    def build():
        rows, now = [], datetime.now(UTC)
        for cur in ((coin, "USDC") if coin in ("BTC", "ETH") else ("USDC",)):
            for r in openfeeds.ask("deribit", "https://www.deribit.com/api/v2/public/get_book_summary_by_currency", {"currency": cur, "kind": "option"}).json().get("result") or []:
                m = re.fullmatch(rf"{coin}(_USDC)?-{DAY}-([\dd]+)-([CP])", r["instrument_name"])
                iv, f, s = (openfeeds.num(r.get(x)) for x in ("mark_iv", "underlying_price", "estimated_delivery_price"))
                if not m or not iv or not f or not s:
                    continue
                end = datetime.strptime(f"{m[2]}{m[3].title()}{m[4]}", "%d%b%y").replace(hour=8, tzinfo=UTC)
                t = (end - now).total_seconds() / YEAR
                if t > 0:
                    rows.append((f"{end:%Y-%m-%d}", t, float(m[5].replace("d", ".")), m[6] == "C", (openfeeds.num(r.get("mark_price")) or 0) * (1 if m[1] else f), f / s, 1.0, iv / 100,
                                 openfeeds.num(r.get("open_interest")) or 0.0, s))
        if not rows:
            raise ValueError(f"Deribit n'a pas d'options sur {coin}.")
        c = pd.DataFrame(rows, columns=["expiry", "t", "strike", "call", "price", "carry", "disc", "iv", "units", "spot"])
        return {"chain": c.drop(columns="spot"), "spot": float(c["spot"].median()), "at": now, "spot_at": now, "source": "Deribit", "delay": "En direct.", "unquoted": 0.0, "missing": 0}
    return openfeeds.kept(f"gex:{coin}", 60, build)


# ---------------------------------------------------------------- from the option's price scale to the chart's

def _under_bars(place: str, key: str) -> pd.Series:
    """Recent prices of the underlying, by the moment they were known."""
    if place == "deribit":
        def build():
            name = f"{key.lower()}_{'usd' if key in ('BTC', 'ETH') else 'usdc'}"
            rows = openfeeds.ask("deribit", "https://www.deribit.com/api/v2/public/get_index_chart_data", {"index_name": name, "range": "1d"}).json()["result"]
            return {"s": pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows], unit="ms", utc=True).as_unit("us"), dtype=float)}
    else:
        def build():
            d = connectors.yahoo(key, "5m", 800)
            return {"s": pd.Series(d["close"].to_numpy(), index=(d["timestamp"] + pd.Timedelta(minutes=5)).dt.as_unit("us"))}
    return openfeeds.kept(f"gex-price:{place}:{key}", 120, build)["s"]


def _chart(n: dict, name: str | None) -> pd.Series:
    """Recent closes of the chart's own series, by the moment they were known. A free source is asked now, a source with a key only through what is stored."""
    c = connectors.CONNECTORS.get(n["connector"] or "")
    if c and not c.keys and c.id not in ("dukascopy", "binancearchive", "demo"):
        def build():
            token = forming.set(True)
            try:
                d = c.fetch(n["symbol"], "5m", 400)
            finally:
                forming.reset(token)
            ends = np.minimum((d["timestamp"] + pd.Timedelta(minutes=5)).dt.as_unit("us"), pd.Timestamp.now("UTC").as_unit("us"))
            return {"s": pd.Series(d["close"].to_numpy(), index=pd.DatetimeIndex(ends))}
        try:
            return openfeeds.kept(f"gex-chart:{c.id}:{n['symbol']}", 60, build)["s"]
        except (ValueError, PermissionError, OSError):
            if name is None:
                raise
    d, step = data.load(name).tail(400), data.TIMEFRAMES.get(n["tf"] or "", 0)
    if not step:
        raise ValueError("L'unité de temps de cette série n'est pas reconnue.")
    if n["tf"] == "1d":
        raise ValueError("Pour placer les niveaux des options sur ce graphique, prends des bougies de 4 h ou moins.")
    return pd.Series(d["close"].to_numpy(), index=(d["timestamp"] + pd.Timedelta(seconds=step)).dt.as_unit("us"))


def convert(chart: pd.Series, under: pd.Series) -> dict:
    """Ratio between two prices of the same thing, read at the same moments: the median of the last 24 common prices. `spread_bp`: how much it moves between them."""
    a = chart[~chart.index.duplicated(keep="last")].sort_index()
    b = under[~under.index.duplicated(keep="last")].sort_index()
    j = pd.merge_asof(a.rename("a").rename_axis("t").reset_index(), b.rename("b").rename_axis("t").reset_index(), on="t", tolerance=pd.Timedelta(minutes=6)).dropna().tail(24)
    if len(j) < 3:
        raise ValueError("Ce graphique et les options n'ont aucun prix au même moment. Actualise la série, puis relance.")
    r = (j["a"] / j["b"]).to_numpy()
    return {"ratio": float(np.median(r)), "measured_at": j["t"].iloc[-1].isoformat(), "points": len(j),
            "spread_bp": round(float(np.percentile(r, 90) - np.percentile(r, 10)) / float(np.median(r)) * 1e4, 1)}


def target(symbol: str) -> tuple[dict, str | None, str, str, str]:
    """(what the chart is, stored name, place of the options, name there, name of its price)."""
    name = symbol if symbol in data.names() else None
    if name:
        n = library.nature(name)
    else:
        up = symbol.strip().upper()
        coin = library.WORDS.get(up, up.lower())
        if coin in COINS:
            n = {"connector": None, "symbol": up, "asset": coin, "instrument": "spot", "tf": None}
        else:
            if not re.fullmatch(r"[\^A-Z0-9.=-]{1,12}", up):
                raise ValueError("Ce nom n'est pas reconnu. Choisis une série chargée, ou écris par exemple SPY, NVDA ou BTC.")
            asset, what = library.identify("yahoo", up)
            n = {"connector": "yahoo", "symbol": up, "asset": asset, "instrument": what, "tf": None}
    asset = n["asset"]
    if asset in COINS:
        return n, name, "deribit", COINS[asset], COINS[asset]
    if asset in CHAINS:
        return n, name, "yahoo", *CHAINS[asset]
    share = n["instrument"] == "share" or (asset and asset not in library.ASSETS and n["connector"] in ("hyperliquid", "dukascopy", "capital", "ig"))
    if share and asset and re.fullmatch(r"[a-z]{1,5}", asset):
        return n, name, "yahoo", asset.upper(), asset.upper()
    raise ValueError(f"Aucune chaîne d'options gratuite pour {library.title(n)}. "
                     "Les niveaux existent pour les indices américains, les actions et ETF américains, l'or, l'argent, le pétrole WTI et les grandes cryptos.")


# ---------------------------------------------------------------- the answer

def _bucket(c: pd.DataFrame, which: str, place: str) -> pd.DataFrame:
    if which == "0dte":
        return c[c["t"] * 365 <= 1] if place == "deribit" else c[c["expiry"] == f"{datetime.now(NY):%Y-%m-%d}"]
    return c[c["t"] * 365 <= BUCKETS[which][1]]


def measure(c: pd.DataFrame, s: float, width: float = 0.15) -> dict:
    """Everything in the option's own price scale. `c`: rows of a chain, `s`: price of the underlying."""
    c = c.assign(gex=exposure(c, s))
    calls, puts = (c[c["call"] == x].groupby("strike") for x in (True, False))
    t = pd.DataFrame({"call_gex": calls["gex"].sum(), "put_gex": puts["gex"].sum(), "call_oi": calls["units"].sum(), "put_oi": puts["units"].sum()}).fillna(0.0)
    t["put_gex"] *= -1
    t["net"], t["oi"] = t["call_gex"] + t["put_gex"], t["call_oi"] + t["put_oi"]
    zero, grid, net = flip(c, s, width)
    main = c.groupby("expiry")["units"].sum().idxmax()  # the date with the most open positions
    e = c[c["expiry"] == main]
    pain = openfeeds.max_pain(*(e[e["call"] == x].groupby("strike")["units"].sum().to_dict() for x in (True, False)))
    f, years = s * float(e["carry"].median()), float(e["t"].max())
    near = e.iloc[np.argsort(np.abs(e["strike"].to_numpy() - f), kind="stable")[:4]]
    iv, k0 = float(near["iv"].mean()), float(near["strike"].iloc[0])
    pair = e[e["strike"] == k0].drop_duplicates("call")
    straddle = float(pair["price"].sum()) if len(pair) == 2 and (pair["price"] > 0).all() else None
    return {"table": t, "net": float(t["net"].sum()), "flip": zero, "grid": grid, "curve": net, "expiry": main, "max_pain": pain, "iv": iv, "years": years,
            "move": s * iv * years ** 0.5, "straddle": straddle, "straddle_strike": k0,
            "call_wall": float(t["call_gex"].idxmax()) if t["call_gex"].max() > 0 else None, "put_wall": float(t["put_gex"].idxmin()) if t["put_gex"].min() < 0 else None,
            "top": [float(x) for x in t["oi"].nlargest(3).index if t.loc[x, "oi"] > 0]}


def levels(symbol: str, bucket: str = "month") -> dict:
    if bucket not in BUCKETS:
        raise ValueError("Choisis 0dte, week, month ou all.")
    n, name, place, chain, price = target(symbol)
    raw = _deribit(chain) if place == "deribit" else _yahoo(chain)
    same = n["connector"] is None and name is None or (n["connector"] == "yahoo" and n["symbol"] == price)
    ratio, spot, chart = 1.0, raw["spot"], None
    conversion = {"needed": False, "from": chain.lstrip("^"), "to": n["symbol"], "ratio": 1.0, "say": "Le graphique et les options ont la même échelle de prix."}
    if name or n["connector"]:
        try:
            chart = _chart(n, name)
        except (ValueError, PermissionError, OSError):
            if not same:
                raise
    if not same:
        got = convert(chart, _under_bars(place, price))
        ratio = got["ratio"]
        old = datetime.now(UTC) - datetime.fromisoformat(got["measured_at"]) > timedelta(days=4)
        conversion = {"needed": True, "from": chain.lstrip("^"), "to": n["symbol"], **got, "old": old,
                      "say": f"Les options portent sur {chain.lstrip('^')}. Leurs strikes sont multipliés par {ratio:.5g}, le rapport entre les deux prix mesuré au même moment."
                             + (" Cette mesure a plus de quatre jours, actualise la série." if old else "")}
    if chart is not None and len(chart) and chart.index[-1] > raw["spot_at"]:  # futures trade when the options sleep
        spot = float(chart.iloc[-1]) / ratio
    c = raw["chain"]
    c = c[(c["units"] > 0) & c["strike"].between(spot * 0.4, spot * 2.5)]
    counts = {b: int(_bucket(c, b, place)["expiry"].nunique()) for b in BUCKETS}
    asked, part, order = bucket, _bucket(c, bucket, place), list(BUCKETS)
    while len(part) < 6 and bucket != "all":
        bucket = order[order.index(bucket) + 1]
        part = _bucket(c, bucket, place)
    if len(part) < 6:
        raise ValueError(f"Trop peu d'options ouvertes sur {chain.lstrip('^')} pour calculer des niveaux.")
    width = 0.3 if place == "deribit" else 0.15
    m = measure(part, spot, width)
    day = datetime.fromisoformat(m["expiry"]).strftime("%d/%m/%Y")
    say = f"Un écart type jusqu'au {day}, selon la volatilité des options. Le prix finit dehors environ une fois sur trois."
    found = [("call_wall", "Mur des calls", m["call_wall"], "Le strike où les calls pèsent le plus. Souvent lu comme un frein à la hausse."),
             ("put_wall", "Mur des puts", m["put_wall"], "Le strike où les puts pèsent le plus. Souvent lu comme un soutien."),
             ("flip", "Bascule du gamma", m["flip"], "À ce prix, l'exposition totale change de signe."),
             ("max_pain", "Max pain", m["max_pain"], f"Le prix où les options du {day} vaudraient le moins au total."),
             ("move_up", "Mouvement attendu, haut", spot + m["move"], say), ("move_down", "Mouvement attendu, bas", spot - m["move"], say),
             *((f"oi_{i + 1}", f"Positions ouvertes, n° {i + 1}", k, "L'un des strikes avec le plus de contrats ouverts.") for i, k in enumerate(m["top"]))]
    whole = m["table"]
    t = whole[(whole.index >= spot * (1 - width)) & (whole.index <= spot * (1 + width))]
    if len(t) > 160:  # far strikes with nothing on them only make the picture heavy
        t = t.loc[t["oi"].nlargest(160).index].sort_index()
    positive = m["net"] >= 0
    notes = [f"{raw['missing']} échéances n'ont pas répondu et manquent au calcul."] if raw["missing"] else []
    if raw["unquoted"] > 0.5:
        notes.append("Le marché des options est fermé ou sans cotation. Les volatilités viennent des derniers échanges, moins sûrs.")
    if raw.get("stale"):
        notes.append("La source ne répond plus. Voici la dernière lecture.")
    if bucket != asked:
        notes.append(f"Aucune option pour « {BUCKETS[asked][0]} ». Voici « {BUCKETS[bucket][0]} ».")
    if m["flip"] is None:
        notes.append(f"L'exposition ne change pas de signe à moins de {width * 100:.0f} % du prix.")
    dates: dict[str, float] = defaultdict(float)
    for (d, call), g in part.assign(gex=exposure(part, spot)).groupby(["expiry", "call"])["gex"].sum().items():
        dates[d] += g if call else -g
    calls = float(whole["call_oi"].sum())
    return {"symbol": symbol, "underlying": chain.lstrip("^"), "spot": spot * ratio, "asof": raw["at"].isoformat(timespec="seconds"), "delay": raw["delay"], "source": raw["source"], "bucket": bucket,
            "buckets": [{"id": k, "label": v[0], "expiries": counts[k]} for k, v in BUCKETS.items()],
            "levels": [{"id": i, "label": label, "price": p * ratio, "raw": p, "away_pct": (p / spot - 1) * 100, "why": why} for i, label, p, why in found if p is not None],
            "strikes": [{"strike": k * ratio, "raw": k, "call_gex": r.call_gex, "put_gex": r.put_gex, "net": r.net, "oi": r.oi, "call_oi": r.call_oi, "put_oi": r.put_oi} for k, r in t.iterrows()],
            "curve": [[p * ratio, v] for p, v in zip(m["grid"][::2], m["curve"][::2], strict=True)], "net": m["net"], "unit": "dollars pour un mouvement de 1 %",
            "flip": None if m["flip"] is None else m["flip"] * ratio,
            "regime": {"id": "positive" if positive else "negative", "label": "Gamma positif" if positive else "Gamma négatif",
                       "why": "Sous cette hypothèse, les couvertures vont contre le mouvement et le calment." if positive else
                       "Sous cette hypothèse, les couvertures suivent le mouvement et l'amplifient."},
            "move": {"expiry": m["expiry"], "pct": m["move"] / spot * 100, "price": m["move"] * ratio, "iv": m["iv"] * 100, "straddle": None if m["straddle"] is None else m["straddle"] * ratio},
            "put_call": float(whole["put_oi"].sum()) / calls if calls else None,
            "expiries": [{"expiry": d, "net": dates[d]} for d in sorted(dates)], "assumption": ASSUMPTION, "conversion": conversion, "notes": notes}


def markets() -> dict:
    """What can be asked, for the menu."""
    return {"assets": [{"id": a, "label": library.ASSETS[a][0], "options": x[0].lstrip("^"), "source": "Yahoo Finance"} for a, x in CHAINS.items()]
            + [{"id": a, "label": library.ASSETS[a][0] if a in library.ASSETS else c, "options": c, "source": "Deribit"} for a, c in COINS.items()],
            "say": "Les actions et ETF américains marchent aussi, avec leurs propres options."}
