"""What a trade usually costs on each kind of market, so that every test pays realistic costs without any setting.

These are estimates, in basis points of the amount traded: published fees of common venues for a small account (December 2026), and
assumptions for the spread and the slippage. A broker can be cheaper or dearer: the screen lets everyone type their own.
Past costs are not known: the same share of the price is charged over the whole history.
"""
from __future__ import annotations

from dataclasses import asdict

from . import library
from .engine import Costs

CONTRACT = 3.0         # dollars per side for one standard future: commission, exchange and clearing
CRYPTO_CONTRACT = 10.0
SHARE = 0.005          # dollars per share and per side
FOREX_NIGHTS, CFD_NIGHTS = 1.0, 3.0  # what the broker adds, percent per year of the position; the interest rate itself is not in it

# Taker fee of a small account, in basis points: (spot, perpetual)
TAKER = {"binance": (10, 5), "bybit": (10, 5.5), "okx": (10, 5), "kraken": (40, 5), "coinbase": (60, 3), "hyperliquid": (7, 4.5), "kucoin": (10, 6), "bitget": (10, 6), "gate": (20, 5)}
OTHER = (20.0, 6.0)
# Spread of brokers, in basis points
SPREAD = {"eurusd": .3, "gbpusd": .5, "usdjpy": .4, "audusd": .6, "usdcad": .6, "usdchf": .6, "gold": .6, "silver": 5, "copper": 5, "platinum": 10, "oil": 5, "brent": 5, "natgas": 15,
          "nasdaq": 1, "sp500": 1, "dow": 1, "dax": 1, "ftse": 1.5, "cac": 1.5, "stoxx": 1.5, "nikkei": 3, "russell": 2.5, "vix": 50, "bond10": 2, "bond30": 3, "btc": 5, "eth": 8, "sol": 15}
FX = ("eurusd", "gbpusd", "usdjpy", "audusd", "usdcad", "usdchf")
CURRENCIES = {"usd", "eur", "gbp", "jpy", "aud", "cad", "chf", "nzd", "sek", "nok", "dkk", "pln", "huf", "czk", "try", "zar", "mxn", "sgd", "hkd", "cnh"}


def is_forex(asset: str | None) -> bool:
    a = asset or ""
    return a in FX or (len(a) == 6 and a[:3] in CURRENCIES and a[3:] in CURRENCIES)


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
        near = asset in ("btc", "eth")
        text = "Crypto au comptant : frais d'un ordre au marché sur cette plateforme, petit compte." if kind == "spot" else \
            "Crypto en contrat : frais d'un ordre au marché sur cette plateforme, petit compte. Le financement toutes les quelques heures n'est pas compté."
        return Costs(1.0 if near else 4.0, 1.0 if near else 3.0, float(fee)), text
    if kind == "share":
        if price <= 0 or "." in n["symbol"].removesuffix(".US"):
            return Costs(4.0, 1.0, 5.0), "Action hors des États-Unis : courtage et spread habituels, estimés."
        return Costs(max(1.0, 0.01 / price * 1e4), 1.0, SHARE / price * 1e4), "Action : un cent de spread et un demi-cent de commission par action. Le coût d'un emprunt pour vendre n'est pas compté."
    if is_forex(asset) or (kind == "spot" and asset in ("gold", "silver", "platinum")):
        return Costs(float(SPREAD.get(asset, 2.0)), 0.3, 0.35, FOREX_NIGHTS), \
            "Forex et métaux : compte à spread réduit avec commission. La marge du broker est comptée chaque nuit, pas l'écart entre les taux des deux devises."
    if kind in ("cfd", "index") or asset in SPREAD:
        return Costs(float(SPREAD.get(asset, 4.0)), 1.0, 0.0, CFD_NIGHTS), \
            "CFD : le broker se paie sur le spread et chaque nuit. Le taux directeur, payé à l'achat et reçu à la vente, n'est pas compté."
    return Costs(), "Marché non reconnu : frais moyens. Entre ceux de ton broker."


def rounded(c: Costs) -> Costs:
    return Costs(**{k: round(v, 3) for k, v in asdict(c).items()})


def suggest(dataset: str) -> tuple[Costs, str]:
    n = library.nature(dataset)
    c, text = estimate(n, library.last_price(dataset))
    return rounded(c), text


def for_feed(connector: str, symbol: str, tf: str, price: float) -> Costs:
    """The same for a live feed that is not stored yet."""
    asset, kind = library.identify(connector, symbol)
    return rounded(estimate({"connector": connector, "symbol": symbol, "tf": tf, "asset": asset, "instrument": kind}, price)[0])
