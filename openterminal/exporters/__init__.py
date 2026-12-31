"""Takes a strategy out of the terminal: Python, Pine Script, MQL5, NinjaScript.

Every target is printed from the same program (core.py, kernels.py, plan.py). What a target cannot say exactly is refused by name.
"""
from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd

from ..derived import BASE
from ..engine import Account, Costs, Result
from ..indicators import CATALOG, Cache
from ..strategy import SIDES, run, validate
from . import mql5, ninja, pine, python_target
from .core import CLOCK, Unsupported
from .kernels import KERNELS
from .plan import check_settings, plan, said

TARGETS = {
    "python": {"label": "Python", "file": "strategy.py", "render": python_target.render},
    "pine": {"label": "Pine Script v6", "file": "strategy.pine", "render": pine.render},
    "mql5": {"label": "MQL5", "file": "strategy.mq5", "render": mql5.render},
    "ninjascript": {"label": "NinjaScript 8", "file": "ExportedStrategy.cs", "render": ninja.render},
}
MINUTES = (1, 5, 15, 30, 60, 240, 1440)

NOTES = {
    "promise": ("Un backtest ne promet rien. Les résultats passés ne disent pas ce que donnera la suite. Teste longtemps sur un compte de démonstration.",
                "A backtest promises nothing. Past results do not say what comes next. Test for a long time on a demo account."),
    "start": ("Les indicateurs qui gardent une mémoire (EMA, RSI, ATR, OBV) dépendent de la première barre chargée. Les premiers trades peuvent différer.",
              "Indicators with a memory (EMA, RSI, ATR, OBV) depend on the first bar loaded. The first trades may differ."),
    "feed": ("Les prix de ta plateforme ne sont pas ceux du terminal. Compare les deux listes de trades avant de conclure.",
             "The prices of your platform are not those of the terminal. Compare both lists of trades before you conclude."),
    "volume": ("Cette stratégie lit le volume. Il change beaucoup d'un fournisseur à l'autre.", "This strategy reads the volume. It changes a lot from one provider to another."),
    "clock": ("Cette stratégie lit l'heure. Les heures sont calculées en UTC, ou à l'heure de la place, jamais à l'heure du graphique.",
              "This strategy reads the time. Hours are computed in UTC, or on the clock of the city, never on the clock of the chart."),
    "pine_path": ("Stop et objectif dans la même bougie : TradingView devine l'ordre d'après l'ouverture, le terminal suppose toujours que le stop passe d'abord.",
                  "Stop and target inside the same bar: TradingView guesses the order from the open, the terminal always assumes that the stop comes first."),
    "pine_gap": ("Si une barre ouvre au-delà de l'objectif, TradingView sort à l'ouverture, plus favorable. Le terminal sort au prix de l'objectif.",
                 "When a bar opens beyond the target, TradingView exits at the open, which is better. The terminal exits at the target price."),
    "pine_cost": ("Pine ne connaît pas un spread en part du prix. Le spread et le glissement sont donc ajoutés à la commission, et le stop est décalé d'autant.",
                  "Pine has no spread as a share of the price. Spread and slippage are therefore added to the commission, and the stop is moved by as much."),
    "pine_tick": ("Stop et objectif sont arrondis au pas de cotation, et les quantités au minimum du marché.", "Stop and target are rounded to the tick, and quantities to the minimum of the market."),
    "pine_nine": ("Pine arrondit les comparaisons à neuf décimales. Sur un actif coté sous 0,0001, un signal peut changer.",
                  "Pine rounds comparisons to nine decimals. On an asset quoted under 0.0001, a signal may change."),
    "pine_turn": ("Lors d'un retournement, la taille est calculée avec le capital à la clôture du signal, pas à l'ouverture suivante.",
                  "On a reversal, the size is computed with the equity at the close of the signal, not at the next open."),
    "mql5_safe": ("EnableTrading est à false : le robot n'envoie aucun ordre sur un compte tant que tu ne le changes pas.",
        "EnableTrading is false: the robot sends no order on an account until you change it."),
    "mql5_hours": ("Vérifie BrokerWinterOffset et BrokerUsSummerTime : l'heure du serveur change d'un courtier à l'autre.",
        "Check BrokerWinterOffset and BrokerUsSummerTime: the server time changes from one broker to another."),
    "mql5_bars": ("Les bougies de 4 heures et de 1 jour sont coupées à l'heure du serveur, pas à l'heure UTC. Elles diffèrent de celles du terminal.",
                  "4 hour and daily bars are cut on the server time, not on UTC. They differ from those of the terminal."),
    "mql5_cost": ("Spread, commission et swap sont ceux de ton courtier. Le terminal ne compte pas les swaps.",
        "Spread, commission and swap are those of your broker. The terminal does not count swaps."),
    "mql5_start": ("Au démarrage, le robot attend un nouveau signal : il ne rejoint pas une position déjà en cours dans le backtest.",
        "At the start, the robot waits for a new signal: it does not join a position already open in the backtest."),
    "nights": ("Le coût des nuits compté par le terminal n'est pas dans ce code. Le résultat sera un peu trop beau pour les positions gardées longtemps.",
               "The cost of nights counted by the terminal is not in this code. The result will be a little too good for positions held for long."),
    "ninja_safe": ("EnableTrading est à false : aucun ordre en temps réel tant que tu ne le changes pas. Le Strategy Analyzer fonctionne quand même.",
                   "EnableTrading is false: no real-time order until you change it. The Strategy Analyzer still works."),
    "ninja_cost": ("Commission et glissement se règlent dans NinjaTrader. Sans ce réglage, le test est gratuit, donc trop beau.",
        "Commission and slippage are set in NinjaTrader. Without them the test is free, so too good."),
    "ninja_size": ("Les quantités sont des nombres entiers de contrats. Si le risque demandé est trop petit pour un contrat, aucun ordre ne part.",
                   "Quantities are whole contracts. When the risk asked is too small for one contract, no order is sent."),
    "ninja_fill": ("NinjaTrader ne publie pas en détail comment il choisit entre stop et objectif dans une même bougie. Le terminal prend toujours le stop.",
                   "NinjaTrader does not publish in detail how it chooses between stop and target inside a bar. The terminal always takes the stop."),
    "ninja_bars": ("Les bougies de 4 heures et de 1 jour suivent les heures de séance du contrat, pas l'heure UTC.", "4 hour and daily bars follow the session hours of the contract, not UTC."),
}
ALWAYS = {"python": (), "pine": ("feed", "pine_cost", "pine_tick", "pine_nine", "pine_turn"), "mql5": ("mql5_safe", "feed", "mql5_cost", "mql5_start"), "ninjascript": ("ninja_safe", "feed",
    "ninja_cost", "ninja_size")}


def plain(text: str, size: int = 80) -> str:
    """A name typed by someone, safe inside a comment or a string of any language. Mail addresses and paths are left out."""
    text = re.sub(r"\S+@\S+|(?:[A-Za-z]:)?(?:[\\/][\w.-]+){2,}", "", str(text))
    return re.sub(r"\s+", " ", re.sub(r"[^\w .,/%+·()=:&-]", " ", text)).strip()[:size]


def notes_for(target: str, spec: dict, minutes: int) -> list[str]:
    g, _ = plan(spec, minutes, native=target == "python")
    used = g.used() | {n.lower() for b in g.blocks if b.native for n in b.native[2]}
    keys = [*ALWAYS[target], "start"] if target != "python" else []
    if target != "python":
        if "volume" in used:
            keys.append("volume")
        if used & set(CLOCK):
            keys += ["clock"] + (["mql5_hours"] if target == "mql5" else [])
        if minutes >= 240 and target in ("mql5", "ninjascript"):
            keys.append({"mql5": "mql5_bars", "ninjascript": "ninja_bars"}[target])
        stop, goal = float(spec.get("sl_atr", 0)), float(spec.get("tp_atr", 0))
        if goal and target == "pine":
            keys.append("pine_gap")
        if stop and goal and target in ("pine", "ninjascript"):
            keys.append({"pine": "pine_path", "ninjascript": "ninja_fill"}[target])
    return keys


def header(spec, target, minutes, market, costs, account, fr, keys, extra, day) -> list[str]:
    t = (lambda a, b: a) if fr else (lambda a, b: b)
    sides = {"long": t("Achat", "Buy"), "short": t("Vente", "Sell"), "exit_long": t("Sortie d'achat", "Exit of a buy"), "exit_short": t("Sortie de vente", "Exit of a sell")}
    out = [f"{t('Stratégie', 'Strategy')} : {plain(spec.get('name') or t('sans nom', 'no name'))}", f"{t('Marché testé', 'Market tested')} : {plain(market) or t('non précisé', 'not given')}",
           f"{t('Unité de temps', 'Timeframe')} : {minutes} min", f"{t('Exporté le', 'Exported on')} : {(day or date.today()).isoformat()}", ""]
    out += [f"{sides[s]} : {t(' ET ', ' AND ').join(said(c) for c in spec[s])}" for s in SIDES if spec.get(s)]
    out += [f"{t('Stop', 'Stop')} : {float(spec.get('sl_atr', 0)):g} ATR, {t('objectif', 'target')} : {float(spec.get('tp_atr', 0)):g} ATR, ATR {int(spec.get('atr', 14))}. 0 = {t('aucun', 'none')}",
            f"{t('Risque', 'Risk')} : {100 * account.risk:g} %, {t('levier maximal', 'maximum leverage')} : {account.max_leverage:g}",
            f"{t('Coûts du backtest', 'Costs of the backtest')} : spread {costs.spread_bps:g} bps, {t('glissement', 'slippage')} {costs.slippage_bps:g} bps, "
            f"commission {costs.commission_bps:g} bps, {t('nuits', 'nights')} {costs.financing:g} % {t('par an', 'per year')}"
            f"{t(' plus le taux du marché', ' plus the market rate') if costs.carry else ''}", ""]
    return out + [NOTES["promise"][not fr], *(NOTES[k][not fr] for k in keys), *extra]


def export(spec: dict, target: str, minutes: int, market: str = "", costs: Costs = Costs(), account: Account = Account(), lang: str = "fr", day: date | None = None) -> dict:
    """The code of a strategy for another platform. Raises a ValueError that names what cannot be exported."""
    if target not in TARGETS:
        raise ValueError(f"Export inconnu : {plain(target)}. Choisis {', '.join(TARGETS)}.")
    if minutes not in MINUTES:
        raise ValueError(f"Unité de temps de {minutes} minutes non prise en charge. Choisis 1, 5, 15, 30, 60, 240 ou 1440 minutes.")
    validate(spec)
    for c in (c for s in SIDES for c in spec.get(s) or []):
        for x in (c["a"], c["b"]):
            if isinstance(x, (int, float)) and not np.isfinite(x):
                raise ValueError("Une condition contient un nombre infini ou absent. Corrige la valeur.")
    fr, t = lang != "en", TARGETS[target]
    try:
        keys = notes_for(target, spec, minutes) + (["nights"] if costs.nights() and target != "python" else [])
        args = (spec, minutes, costs, account)
        if target == "python":
            check_settings(spec)
            _, extra = python_target.render(*args, [], fr)
            code, _ = python_target.render(*args, header(spec, target, minutes, market, costs, account, fr, keys, extra, day), fr)
        else:
            extra = []
            check_settings(spec)
            code, _ = t["render"](*args, header(spec, target, minutes, market, costs, account, fr, keys, extra, day), fr, plain(spec.get("name") or "Strategy", 50))
    except Unsupported as e:
        more = "Remplace-le, ou choisis l'export Python." if target != "python" else "Remplace-le par un indicateur proche."
        raise ValueError(f"Export {t['label']} impossible, non pris en charge à l'identique : {e}. {more}") from e
    return {"target": target, "label": t["label"], "file": t["file"], "code": code, "warnings": [NOTES["promise"][not fr], *(NOTES[k][not fr] for k in keys), *extra]}


def exportable(name: str, target: str) -> bool:
    return not {name, BASE.get(name, (name,))[0]} & python_target.REFUSED if target == "python" else name in KERNELS


def coverage() -> dict:
    """How many indicators of the catalogue each target says exactly."""
    return {t: {"label": v["label"], "count": sum(exportable(n, t) for n in CATALOG), "total": len(CATALOG),
                "refused" if t == "python" else "names": sorted(n for n in CATALOG if exportable(n, t) != (t == "python"))} for t, v in TARGETS.items()}


def replay(code: str, df: pd.DataFrame) -> list[tuple]:
    """Runs an exported Python file on bars, without the optional compiler: (entry, exit, side, entry price, exit price, reason)."""
    space: dict = {"__name__": "exported"}
    exec(compile(code.replace("    from numba import njit", "    raise ImportError"), "exported.py", "exec"), space)  # our own text, printed above
    table, _ = space["backtest"](df.reset_index(drop=True))
    return [(a.isoformat(), b.isoformat(), int(s), x, y, r) for a, b, s, x, y, r in zip(table["entry_time"], table["exit_time"], table["side"], table["entry"], table["exit"], table["reason"],
        strict=True)]


def same_trades(mine: list[tuple], other: list[tuple], tol: float = 1e-7) -> int:
    """Trades equal in time, side and reason, and in price within `tol`."""
    seen = {(x[0], x[2]): x for x in other}
    return sum(1 for x in mine if (y := seen.get((x[0], x[2]))) and y[1] == x[1] and y[5] == x[5] and abs(y[3] / x[3] - 1) <= tol and abs(y[4] / x[4] - 1) <= tol)


def rows(r: Result) -> list[tuple]:
    return [(t["entry_time"], t["exit_time"], t["side"], t["entry"], t["exit"], t["reason"]) for t in r.trades_table()]


def check(spec: dict, df: pd.DataFrame, minutes: int, costs: Costs = Costs(), account: Account = Account(), bars: int = 4000) -> dict:
    """Runs the calculations of the export on the last bars and compares the trades with the engine of the terminal."""
    df = df.tail(bars).reset_index(drop=True)
    mine = rows(run(spec, Cache(df), costs, account))
    other = replay(python_target.render(spec, minutes, costs, account, [], True)[0], df)
    return {"bars": len(df), "trades": len(mine), "exported": len(other), "same": same_trades(mine, other)}
