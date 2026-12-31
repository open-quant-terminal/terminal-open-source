"""Standalone Python: numpy and pandas only."""
from __future__ import annotations

import ast
import functools
import inspect
import json
import textwrap

import numpy as np

from .. import engine
from ..derived import BASE, READINGS, reading, scaled, twist
from ..indicators import CATALOG, Cache
from ..nights import needed, nightly
from ..strategy import SIDES
from .closure import Copier, _source
from .core import PythonPrinter, Unsupported
from .plan import plan, said

ONLY_COMPILED = {"MANNKENDALL"}  # written for the compiler: plain Python refuses its subtraction of booleans
FROM_TALIB = {n for n, i in CATALOG.items() if i.compute.__qualname__.startswith("_talib")}


def _reference(name):
    from ..reference import REFERENCE
    return REFERENCE.get(name)


REFUSED = {"MANNKENDALL", "FISHER", "KVO", "SWAK_BP"}  # no copy that agrees with the terminal: tests/test_export.py checks this list
REFUSED |= {  # readings whose indicator can be copied, but where the last decimals or the first bars change the answer
    "ATR_PUSH", "HT_DCPHASE_DAY", "HT_PHASOR_DAY", "HT_SINE_DAY", "MCGD_CROSS", "MINUS_DI_DAY", "MINUS_DI_PACE", "MINUS_DM_DAY", "PLUS_DI_DAY", "PLUS_DI_PACE",
    "PLUS_DM_DAY", "STC_PACE", "STOCHRSI_DAY", "SWAK_2PHP_DAY", "SWAK_HP_DAY", "VIDYA_CROSS"}


@functools.lru_cache(maxsize=512)
def trusted(name: str, params: tuple) -> tuple:
    """For a TA-Lib function written again from its definition: () when both agree everywhere, else where they differ (keys of SPECIAL)."""
    from ..connectors import demo
    seen: set[str] = set()
    for symbol, step in (("A", 0), ("B", 0), ("F3", 2)):
        df = demo(symbol, "1h", 1200)
        if step:  # prices that move by big steps: windows with no movement at all
            df[["open", "high", "low", "close"]] = (df[["open", "high", "low", "close"]] / step).round() * step
        mine = Cache(df).get(name, dict(params))
        try:
            other = _reference(name)(df, dict(params))
        except (NotImplementedError, KeyError, TypeError) as e:
            raise Unsupported(name) from e
        for a, b in zip(mine, other if isinstance(other, tuple) else (other,), strict=True):
            b = np.asarray(b, "float64")
            scale = max(float(np.nanmean(np.abs(a))), 1e-12) if np.isfinite(a).any() else 1.0
            far = (np.isnan(a) != np.isnan(b)) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) > 1e-7 * scale)
            if far[400:].any() and not step:
                raise Unsupported(name)
            if far.any():
                seen.add("flat" if far[400:].any() else "start")
    return tuple(sorted(seen))


def _embed(copier: Copier, name: str, params: dict, outs) -> tuple[list[str], tuple]:
    if name in BASE:
        return _reading(copier, name, params, outs)
    note = ()
    if name in ONLY_COMPILED:
        raise Unsupported(name)
    if name in FROM_TALIB:
        if _reference(name) is None:
            raise Unsupported(name)
        note = trusted(name, tuple(params.items()))
        call, args = _reference(name), repr(params)
    else:
        call, args = CATALOG[name].compute, ", ".join(f"{k}={v!r}" for k, v in params.items())
    try:
        fn = copier.value(call, name.lower())
    except ValueError as e:
        raise Unsupported(f"{name} : {e}") from e
    line = f"{', '.join(outs)}{',' if len(outs) == 1 else ''} = columns({fn}(df{', ' + args if args else ''}))"
    return [line], note


def _reading(copier: Copier, name: str, params: dict, outs) -> tuple[list[str], tuple]:
    """A reading of derived.py: the indicator it is made on, then what is done with it."""
    if name in REFUSED:
        raise Unsupported(name)
    base, key, which = BASE[name]
    r, usual = READINGS[key], CATALOG[base].params
    if base in ONLY_COMPILED:
        raise Unsupported(name)
    note, mine = set(), {**usual, **{k: v for k, v in params.items() if k not in r.params}}
    try:
        if base in FROM_TALIB:
            for scale in {1, int(params.get("wide", 1))}:
                note |= set(trusted(base, tuple(scaled(mine, scale).items())))
            note |= set(trusted(name, tuple(params.items())))
            fn = f"lambda df, **q: {copier.value(_reference(base), base.lower())}(df, q)"
        else:
            fn = copier.value(CATALOG[base].compute, base.lower())
            if lost := {k: v for k, v in usual.items() if k in r.params}:
                fn = f"lambda df, **q: {fn}(df, **{{**q, **{lost!r}}})"
        made, calc = copier.value(reading, "reading"), copier.value(r.compute, key.lower())
    except ValueError as e:
        raise Unsupported(f"{name} : {e}") from e
    return [f"{', '.join(outs)}{',' if len(outs) == 1 else ''} = columns({made}(df, {params!r}, {fn}, {calc}, {which!r}, {tuple(r.params)!r}, *{twist(base, key)!r}))"], tuple(sorted(note))


SPECIAL = {"start": ("{} : les premières barres peuvent différer du terminal, le temps que le calcul se stabilise.",
                     "{}: the first bars may differ from the terminal, until the calculation settles."),
           "flat": ("{} : quand le prix ne bouge pas du tout sur la période, la valeur peut différer de celle du terminal.",
                    "{}: when the price does not move at all over the period, the value may differ from the terminal.")}
ENGINE = ("_record", "_run")


def _engine() -> str:
    """The fill rules of the terminal, copied from engine.py."""
    text, tree = _source(engine.__name__)
    out = [ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ENGINE]
    return "\n\n\n".join(f"@njit\n{x}" for x in out)


def render(spec: dict, minutes: int, costs, account, head: list[str], fr: bool, strict: bool = False) -> tuple[str, list[str]]:
    g, res = plan(spec, minutes, native=True)
    p, copier, notes, body = PythonPrinter(g, strict), Copier(), [], []
    copier.names.update(dict.fromkeys(("df", "compute", "backtest", "columns", "nightly", "njit", "sure", "main", "CASH", "RISK", *ENGINE)))
    p.series |= {"bars"}
    clock = sorted(x for x in p.series & set(_CLOCK) if x in g.used())
    for b in g.blocks:
        body.append(f"\n    # {b.title}" if b.title else "")
        if b.native:
            lines, note = _embed(copier, *b.native)
            body += ["    " + x for x in lines]
            notes += [SPECIAL[k][not fr].format(b.native[0]) for k in note]
        else:
            body += [f"    {o} = [nan] * n" for o in b.outs]
            body += ["    for i in range(n):", *p.body(b.code[0].body, 2)]
    named = {s: [said(c) for c in spec.get(s) or []] for s in SIDES}
    rules = [f"#   {s} : {' ET '.join(v) if fr else ' AND '.join(v)}" for s, v in named.items() if v]
    extra = "\n\n\n".join(copier.lines)
    imports = sorted({"import math", "import sys", "import numpy as np", "import pandas as pd", *copier.imports}, key=lambda s: (s.startswith("from"), s))
    clocks = "".join(f"    {x} = {_CLOCK[x]}\n" for x in clock)
    t = (lambda a, b: a) if fr else (lambda a, b: b)
    text = f'''{chr(10).join("# " + x if x else "#" for x in head)}
#
{chr(10).join(rules)}
#
# {t("Utilisation : python fichier.py bougies.csv", "Usage: python file.py bars.csv")}
# {t("Colonnes du CSV : timestamp (UTC), open, high, low, close, volume. Le timestamp est l'ouverture de la bougie.",
    "CSV columns: timestamp (UTC), open, high, low, close, volume. The timestamp is the opening of the bar.")}
from __future__ import annotations

{chr(10).join(imports)}

try:
    from numba import njit  # {t("facultatif : seulement plus rapide", "optional: only faster")}
except ImportError:
    def njit(f):
        return f

nan = float("nan")

# {t("Réglages d'argent et de coûts", "Money and costs")}
CASH = {account.cash!r}
RISK = {account.risk!r}  # {t("part du capital perdue si le stop est touché", "share of the capital lost when the stop is hit")}
ALLOCATION = {account.allocation!r}  # {t("part du capital investie quand il n'y a pas de stop", "share of the capital invested when there is no stop")}
MAX_LEVERAGE = {account.max_leverage!r}
ALLOW_SHORT = {account.allow_short!r}
SPREAD_BPS, SLIPPAGE_BPS, COMMISSION_BPS = {costs.spread_bps!r}, {costs.slippage_bps!r}, {costs.commission_bps!r}
FINANCING = {costs.financing!r}  # {t("% par an de la position, payé chaque nuit au broker", "% per year of the position, paid to the broker each night")}
CARRY = {costs.carry!r}  # {t("taux du marché, différent à l'achat et à la vente", "market rate, not the same for a buyer and a seller")}
RATES = {json.dumps(needed(costs.carry))}
STOP_ATR, TARGET_ATR = {float(spec.get("sl_atr", 0))!r}, {float(spec.get("tp_atr", 0))!r}  # {t("0 = aucun", "0 = none")}


def columns(x):
    return [np.asarray(v, "float64").tolist() for v in (x if isinstance(x, (tuple, list)) else (x,))]


{_SURE if strict else ""}{extra + chr(10) * 3 if extra else ""}def compute(df):
    """{t("Position voulue à chaque clôture, distance du stop et de l'objectif. La barre i ne lit que les barres 0 à i.",
        "Wanted position at each close, distance of the stop and of the target. Bar i only reads bars 0 to i.")}"""
    n = len(df)
    open, high, low, close, volume = (df[k].astype("float64").tolist() for k in ("open", "high", "low", "close", "volume"))
{clocks}{chr(10).join(body)}
    atr = np.array({res["atr"] or "[0.0] * n"})
    return np.array({res["target"]}).astype("int64"), atr * STOP_ATR if STOP_ATR else np.zeros(n), atr * TARGET_ATR if TARGET_ATR else np.zeros(n)


# {t("Exécution : une décision à la clôture est exécutée à l'ouverture suivante. Stop et objectif dans la même bougie : le stop passe d'abord.",
    "Execution: a decision at the close is executed at the next open. Stop and target inside the same bar: the stop comes first.")}
{_engine()}


{inspect.getsource(nightly)}

def backtest(df):
    target, stop, goal = compute(df)
    o, h, low, c = (df[k].to_numpy("float64") for k in ("open", "high", "low", "close"))
    nights = nightly(df["timestamp"], FINANCING, CARRY, RATES)
    equity, _, _, _, trades = _run(o, h, low, c, target, stop, goal, float(CASH), float(RISK), float(ALLOCATION), float(MAX_LEVERAGE), ALLOW_SHORT,
                                   (SPREAD_BPS / 2 + SLIPPAGE_BPS) / 1e4, COMMISSION_BPS / 1e4, nights)
    when = df["timestamp"].reset_index(drop=True)
    table = pd.DataFrame([{{"entry_time": when[int(t[0])], "exit_time": when[int(t[1])], "side": int(t[2]), "entry": t[3], "exit": t[4], "size": t[5], "pnl": t[6],
                           "reason": ("signal", "stop", "target", "end")[int(t[7])]}} for t in trades],
                         columns=["entry_time", "exit_time", "side", "entry", "exit", "size", "pnl", "reason"])
    return table, equity


def main():
    if len(sys.argv) < 2:
        sys.exit("{t("Donne un fichier CSV de bougies.", "Give a CSV file of bars.")}")
    df = pd.read_csv(sys.argv[1])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    trades, equity = backtest(df)
    if len(sys.argv) > 2:
        trades.to_csv(sys.argv[2], index=False)
    print(trades.tail(20).to_string(index=False))
    print(len(trades), "trades,", round(100 * (equity[-1] / CASH - 1), 2), "%")


if __name__ == "__main__":
    main()
'''
    return text, notes


_SURE = textwrap.dedent('''\
    def sure(x):
        """Tests only: a missing value must never be compared."""
        if x != x:
            raise ValueError("missing value compared")
        return x


    ''')


def _town(zone):
    t = f'df["timestamp"].dt.tz_convert("{zone}").dt.tz_localize(None)'
    return f'({t} - pd.Timestamp("1970-01-01")).dt.days.astype("float64").tolist()', f'({t}.dt.hour * 60 + {t}.dt.minute).astype("float64").tolist()'


_CLOCK = {"utc_month": '(df["timestamp"].dt.year * 12 + df["timestamp"].dt.month - 1).astype("float64").tolist()'}
for _k, _z in {"utc": "UTC", "ny": "America/New_York", "london": "Europe/London", "berlin": "Europe/Berlin", "tokyo": "Asia/Tokyo"}.items():
    _CLOCK[f"{_k}_day"], _CLOCK[f"{_k}_minute"] = _town(_z)
