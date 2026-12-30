"""Pine Script v6 strategy."""
from __future__ import annotations

from .core import CLOCK, PinePrinter, Unsupported, number
from .plan import plan

ZONES = {"utc": "UTC", "ny": "America/New_York", "london": "Europe/London", "berlin": "Europe/Berlin", "tokyo": "Asia/Tokyo"}


def clock(name: str) -> str:
    if name == "utc_month":
        return 'year(time, "UTC") * 12.0 + month(time, "UTC") - 1.0'
    town, what = name.split("_")
    z = f'"{ZONES[town]}"'
    if what == "minute":
        return f"hour(time, {z}) * 60.0 + minute(time, {z})"
    return f'math.floor(timestamp("UTC", year(time, {z}), month(time, {z}), dayofmonth(time, {z}), 0, 0) / 86400000.0)'


def render(spec, minutes, costs, account, head, fr, title):
    g, res = plan(spec, minutes)
    far = g.reach() + 10
    if far > 5000:
        raise Unsupported(f"recul de {far} barres, 5000 au plus")
    p = PinePrinter(g)
    used = g.used()
    t = (lambda a, b: a) if fr else (lambda a, b: b)
    # Spread and slippage are a share of the price, which Pine cannot say: they are paid through the commission, and the stop is moved by as much.
    fill = costs.fill()
    paid = number(round(100 * (costs.commission_bps / 1e4 + fill), 10))
    sl, tp = float(spec.get("sl_atr", 0)), float(spec.get("tp_atr", 0))
    lines = "\n".join([*(f"float {x} = {clock(x)}" for x in CLOCK if x in used), *p.blocks()])
    declare = (f'strategy("{title}", overlay = true, initial_capital = {account.cash:g}, pyramiding = 0, commission_type = strategy.commission.percent, '
               f"commission_value = {paid}, slippage = 0, margin_long = 0, margin_short = 0, process_orders_on_close = false, calc_on_every_tick = false, max_bars_back = {far})")
    text = f'''{chr(10).join("// " + x if x else "//" for x in head)}
//@version=6
{declare}

// {t("Réglages d'argent", "Money settings")}
float riskPercent = input.float({number(100 * account.risk)}, "{t("Risque par trade, en % du capital", "Risk per trade, % of equity")}", minval = 0.0, step = 0.1)
float allocation = input.float({number(100 * account.allocation)}, "{t("Part du capital sans stop, en %", "Share of equity without a stop, %")}", minval = 0.0)
float maxLeverage = input.float({number(account.max_leverage)}, "{t("Levier maximal", "Maximum leverage")}", minval = 0.0)
float fixedQuantity = input.float(0.0, "{t("Quantité fixe, 0 pour utiliser le risque", "Fixed quantity, 0 to use the risk")}", minval = 0.0)
bool allowShort = input.bool({str(account.allow_short).lower()}, "{t("Autoriser les ventes", "Allow short trades")}")
float stopAtr = input.float({number(sl)}, "{t("Stop en ATR, 0 pour aucun", "Stop in ATR, 0 for none")}", minval = 0.0, step = 0.1)
float targetAtr = input.float({number(tp)}, "{t("Objectif en ATR, 0 pour aucun", "Target in ATR, 0 for none")}", minval = 0.0, step = 0.1)
bool checkTimeframe = input.bool(true, "{t("Refuser une autre unité de temps", "Refuse another timeframe")}")
float fillCost = {number(round(fill, 12))} // {t("demi-spread et glissement, en part du prix", "half spread and slippage, as a share of the price")}

if checkTimeframe and barstate.isfirst and timeframe.in_seconds() != {minutes * 60}
    runtime.error("{t(f"Cette stratégie a été testée en {minutes} minutes. Change l'unité de temps du graphique.",
        f"This strategy was tested on {minutes} minute bars. Change the timeframe of the chart.")}")

{lines}

// {t("Ordres : décision à la clôture, exécution à l'ouverture suivante", "Orders: decision at the close, execution at the next open")}
float atrNow = {res["atr"] or "0.0"}
float stopDistance = stopAtr > 0.0 ? atrNow * stopAtr : 0.0
float goalDistance = targetAtr > 0.0 ? atrNow * targetAtr : 0.0
var int blocked = 0 // {t("sens fermé par un stop ou un objectif : il attend un nouveau signal", "side closed by a stop or a target: it waits for a new signal")}
var int expected = 0
int side = strategy.position_size > 0.0 ? 1 : strategy.position_size < 0.0 ? -1 : 0
if expected != 0 and side == 0
    blocked := expected
int want = {res["target"]} > 0.0 ? 1 : {res["target"]} < 0.0 ? -1 : 0
if want < 0 and not allowShort
    want := 0
if want != blocked or math.abs({res["target"]}) == 2.0
    blocked := 0
expected := side
bool ready = stopAtr == 0.0 or (not na(stopDistance) and stopDistance > 0.0)
float quantity = 0.0
if want != 0 and want != side and blocked == 0 and ready and strategy.equity > 0.0
    float worth = close * syminfo.pointvalue
    quantity := fixedQuantity > 0.0 ? fixedQuantity : stopAtr > 0.0 ? strategy.equity * riskPercent / 100.0 / (stopDistance * syminfo.pointvalue) : strategy.equity * allocation / 100.0 / worth
    quantity := math.min(quantity, strategy.equity * maxLeverage / worth)
if quantity > 0.0
    float lossTicks = stopAtr > 0.0 ? math.max(1.0, (stopDistance - close * fillCost) / syminfo.mintick) : na
    float gainTicks = targetAtr > 0.0 ? math.max(1.0, (goalDistance + close * fillCost) / syminfo.mintick) : na
    strategy.entry(want > 0 ? "Long" : "Short", want > 0 ? strategy.long : strategy.short, qty = quantity)
    if stopAtr > 0.0 or targetAtr > 0.0
        strategy.exit(want > 0 ? "Exit long" : "Exit short", from_entry = want > 0 ? "Long" : "Short", loss = lossTicks, profit = gainTicks, comment_loss = "stop", comment_profit = "target")
    expected := want
else if side != 0 and want != side
    strategy.close(side > 0 ? "Long" : "Short", comment = "signal")
    expected := 0
'''
    return text, []
