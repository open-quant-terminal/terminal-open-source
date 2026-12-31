"""What a trade usually costs on each kind of market, so that every test pays realistic costs without any setting.

These are estimates, in basis points of the amount traded: published fees of common venues for a small account (December 2026), and
assumptions for the spread and the slippage. A broker can be cheaper or dearer: the screen lets everyone type their own.
Past costs are not known: the same share of the price is charged over the whole history.
"""
from __future__ import annotations

from dataclasses import asdict

from . import library, nights
from .engine import Costs

CONTRACT = 3.0         # dollars per side for one standard future: commission, exchange and clearing
CRYPTO_CONTRACT = 10.0
SHARE = 0.005          # dollars per share and per side
# What the broker adds to the market rate, percent per year of the position (see nights.py)
FOREX_NIGHTS, CFD_NIGHTS, CRYPTO_CFD_NIGHTS = 1.0, 3.0, 5.0
CRYPTO_LOAN, SHARE_LOAN = "borrow:5", "borrow:0.5"  # paid by a seller only
MONEY = {"dax": "EUR", "cac": "EUR", "stoxx": "EUR", "ftse": "GBP", "nikkei": "JPY", "nasdaq": "USD", "sp500": "USD", "dow": "USD", "russell": "USD"}

# Taker fee of a small account, in basis points: (spot, perpetual)
TAKER = {"binance": (10, 5), "bybit": (10, 5.5), "okx": (10, 5), "kraken": (40, 5), "coinbase": (60, 3), "hyperliquid": (7, 4.5), "kucoin": (10, 6), "bitget": (10, 6), "gate": (20, 5)}
OTHER = (20.0, 6.0)
# Spread of brokers, in basis points
SPREAD = {"eurusd": .3, "gbpusd": .5, "usdjpy": .4, "audusd": .6, "usdcad": .6, "usdchf": .6, "gold": .6, "silver": 5, "copper": 5, "platinum": 10, "oil": 5, "brent": 5, "natgas": 15,
          "nasdaq": .6, "sp500": .7, "dow": .6, "dax": .6, "ftse": 1, "cac": 1.5, "stoxx": 2.5, "nikkei": 2, "russell": 1.5, "vix": 50, "bond10": 2, "bond30": 3, "btc": 5, "eth": 8, "sol": 15}
FX = ("eurusd", "gbpusd", "usdjpy", "audusd", "usdcad", "usdchf")
CURRENCIES = {"usd", "eur", "gbp", "jpy", "aud", "cad", "chf", "nzd", "sek", "nok", "dkk", "pln", "huf", "czk", "try", "zar", "mxn", "sgd", "hkd", "cnh"}


def is_forex(asset: str | None) -> bool:
    a = asset or ""
    return a in FX or (len(a) == 6 and a[:3] in CURRENCIES and a[3:] in CURRENCIES)


def pair(asset: str) -> str:
    """The rate difference of a currency pair, or nothing when a central bank is missing."""
    a, b = asset[:3].upper(), asset[3:].upper()
    return f"fx:{a}:{b}" if nights.known(a) and nights.known(b) else ""


def venue(connector: str | None, symbol: str) -> str:
    if connector == "crypto":
        name = symbol.partition(":")[0].lower()
        return {"gateio": "gate", "okex": "okx"}.get(name, name)
    return {"binancearchive": "binance"}.get(connector or "", connector or "")


def estimate(n: dict, price: float) -> tuple[Costs, str]:
    """Costs of a market from what it is (`library.nature`) and its last price, with the sentence that explains them."""
    asset, kind = n["asset"], n["instrument"]
    coin = n["connector"] in ("crypto", "binancearchive", "hyperliquid") or asset in ("btc", "eth", "sol")
    if kind == "future" and n["connector"] not in ("crypto", "binancearchive"):
        tick = library.ASSETS[asset][3] if asset in library.ASSETS else None
        if not tick or price <= 0:
            return Costs(1.0, 0.5, 0.1), "Future : spread et commission habituels, estimés."
        size, value = tick
        step, paid = size / price * 1e4, (CRYPTO_CONTRACT if asset in ("btc", "eth") else CONTRACT) / (price * value) * 1e4
        return Costs(step, step / 2, paid), "Future : un tick de spread, un demi-tick de glissement, et la commission d'un contrat standard. Un micro contrat coûte plus cher en proportion."
    if coin and kind in ("spot", "perp", "future"):
        fee = TAKER.get(venue(n["connector"], n["symbol"]), OTHER)[kind != "spot"]
        place = venue(n["connector"], n["symbol"])
        wide = (2.5 if place in ("kraken", "coinbase", "yahoo") else 0.2, 0.5) if asset in ("btc", "eth") else (2.0, 2.0)
        text = "Crypto au comptant : frais d'un ordre au marché sur cette plateforme, petit compte." if kind == "spot" else \
            "Crypto en contrat : frais d'un ordre au marché sur cette plateforme, petit compte. " \
            "L'acheteur paie le financement habituel, 0.01% toutes les 8 heures. Ce que le vendeur reçoit souvent n'est pas compté."
        if ":" in n["symbol"] and n["connector"] == "hyperliquid":
            fee = 2 * fee  # markets opened by others on this venue charge twice the fee
        return Costs(*wide, float(fee), 0.0, CRYPTO_LOAN if kind == "spot" else "perp"), text
    if kind == "share":
        if price <= 0 or "." in n["symbol"].removesuffix(".US"):
            return Costs(4.0, 1.0, 5.0, 0.0, SHARE_LOAN), \
                "Action hors des États-Unis : courtage et spread habituels, estimés. Vendre à découvert coûte 0.5% par an d'emprunt."
        return Costs(max(1.0, 0.01 / price * 1e4), 1.0, SHARE / price * 1e4, 0.0, SHARE_LOAN), \
            "Action : un cent de spread et un demi-cent de commission par action. " \
            "Vendre à découvert coûte 0.5% par an d'emprunt, bien plus sur une action rare."
    if is_forex(asset) or (kind in ("spot", "cfd", "unknown") and asset in ("gold", "silver", "platinum")):
        carry = pair(asset) if is_forex(asset) else "metal:USD"
        return Costs(float(SPREAD.get(asset, 2.0)), 0.3, 0.35, FOREX_NIGHTS, carry), \
            ("Forex et métaux : compte à spread réduit avec commission. Le swap de chaque nuit suit les vrais taux des banques centrales, "
             "plus 1% par an pour le broker. Il est triple le mercredi." if carry else
             "Forex : compte à spread réduit avec commission. Le taux d'une de ces devises n'est pas connu, seule la marge du broker est comptée chaque nuit.")
    if kind in ("cfd", "index") or asset in SPREAD:
        if asset in ("btc", "eth", "sol"):
            return Costs(float(SPREAD[asset]), 1.0, 0.0, CRYPTO_CFD_NIGHTS, "hold:15"), \
                "CFD crypto : les nuits coûtent très cher, environ 20% par an à l'achat et 5% à la vente. Certains brokers prennent 30% des deux côtés."
        if asset in MONEY:
            return Costs(float(SPREAD.get(asset, 4.0)), 0.5, 0.0, CFD_NIGHTS, f"cfd:{MONEY[asset]}"), \
                "CFD sur indice : le broker se paie sur le spread et chaque nuit, 3% par an. L'acheteur paie en plus le taux directeur, le vendeur le reçoit."
        if n["connector"] == "dukascopy" and n["symbol"].upper().endswith("USUSD"):
            return Costs(4.0, 1.0, 0.0, CFD_NIGHTS, "cfd:USD"), "CFD sur action : 3% par an pour le broker, plus le taux du dollar, payé à l'achat et reçu à la vente."
        return Costs(float(SPREAD.get(asset, 4.0)), 1.0, 0.0, CFD_NIGHTS, "cfd"), "CFD : le broker se paie sur le spread et chaque nuit, 3% par an."
    return Costs(), "Marché non reconnu : frais moyens. Entre ceux de ton broker."


def rounded(c: Costs) -> Costs:
    return Costs(**{k: v if isinstance(v, str) else round(v, 3) for k, v in asdict(c).items()})


def suggest(dataset: str) -> tuple[Costs, str]:
    n = library.nature(dataset)
    c, text = estimate(n, library.last_price(dataset))
    return rounded(c), text


def for_feed(connector: str, symbol: str, tf: str, price: float) -> Costs:
    """The same for a live feed that is not stored yet."""
    asset, kind = library.identify(connector, symbol)
    return rounded(estimate({"connector": connector, "symbol": symbol, "tf": tf, "asset": asset, "instrument": kind}, price)[0])
