"""How each indicator is read as "up" or "down". Used by the sentence reader and by the random generator, so both know the whole catalogue."""
from __future__ import annotations

from . import concepts, derived
from .indicators import CATALOG, PACKS

FIFTY = {"RSI", "MFI", "IMI", "PSY", "ULTOSC", "STC", "CRSI", "PERCENTRANK", "LAGUERRERSI", "RMI", "TII", "UPVOLUME", "RVI"}
SIGNED = {"CMF", "TWIGGS", "BOP", "CMO", "CMOU", "AROONOSC", "TSI", "CTI", "CCI", "MOM", "ROC", "ROCP", "TRIX", "APO", "PPO", "AO", "AC", "COPPOCK", "DPO", "DOSC", "ZSCORE",
          "FOSC", "QSTICK", "LINEARREG_SLOPE", "LINEARREG_ANGLE", "SQZMOM", "RCI", "VZO", "RATING", "ELDERIMPULSE", "DISPARITY", "PFE", "AMOM", "STRUCTURE", "TTMTREND",
          "EFI", "EMV", "ADOSC", "ROOFING", "SWAK_BP", "SWAK_HP", "SWAK_2PHP", "FVG", "STREAK", "BODY", "SHARPE", "SORTINO", "PSO",
          "MSS", "SWINGTREND", "VOLIMBALANCE", "DISPLACEMENT", "SWEEP", "TURTLESOUP", "JUDAS", "DELTA", "DELTASHARE", "CVD", "CVDROLL", "DELTADIV", "BVC", "ABSORPTION",
          "CLIMAX", "NODEMAND", "WEISWAVE", *(x[0] for x in concepts.LIST if x[4] == concepts.SIDE),
          "WICKS", "MADISTANCE", "MASLOPE", "VWAPDIST", "DAYMOVE", "CAMPAIGN"}
PAIR = {"MACD": (0, 1), "MACDEXT": (0, 1), "MACDFIX": (0, 1), "MACDV": (0, 1), "STOCH": (0, 1), "STOCHF": (0, 1), "STOCHRSI": (0, 1), "KDJ": (0, 1), "KST": (0, 1),
        "KSTEXT": (0, 1), "SMI": (0, 1), "WAVETREND": (0, 1), "FISHER": (0, 1), "KVO": (0, 1), "VORTEX": (0, 1), "AROON": (1, 0), "HT_SINE": (1, 0), "VWMACD": (0, 1),
        "SMIERGODIC": (0, 1), "VIGOR": (0, 1), "PMO": (0, 1), "QQE": (0, 1), "RWI": (0, 1), "CYBERCYCLE": (0, 1), "MAMA": (0, 1), "ALLIGATOR": (2, 0), "ICHIMOKU": (0, 1)}
RISING = {"OBV", "AD", "PVT", "NVI", "PVI", "WAD", "ASI", "HA"}
DOJI = {"CDLDOJI", "CDLLONGLEGGEDDOJI", "CDLRICKSHAWMAN"}  # hesitation candles: always positive, yet they give no direction
NEUTRAL = DOJI | {"CDLHIGHWAVE", "CDLSPINNINGTOP", "CDLSHORTLINE"}  # hesitation too: their sign is only the colour of the candle
STRENGTH = {*DOJI, *(e.name for e in PACKS.values() if e.stance == ("strength",)),
            "ADX", "ADXR", "DX", "ER", "VHF", "CHOP", "CHOPTR", "ATR", "NATR", "STDDEV", "VAR", "BBW", "REALVOL", "ULCER", "ULCER_ROLL", "RVOL", "PARKINSON",
            "GARMANKLASS",
            "YANGZHANG", "WIDTH", "ATRRANK", "TRANGE", "ADR", "MASSI", "CVI", "ROGERSSATCHELL", "AVGDEV", "HURST", "VOLUMEZ", "VOLRATIO", "PVO", "VOLOSC",
            "VPIN", "EFFORT", "TIMEVOLUME", "AMIHUD", "ROLLSPREAD", "CORWIN", "EWMAVOL", "DAYUSED", "VARRATIO", "DOWNSHARE"}
CHANNEL = {"BBANDS": 1, "KC": 1, "KELTNER": 1, "ACCBANDS": 1, "MAENV": 1, "DONCHIAN": 1, "REGCHANNEL": 1}
SIDE = {"SUPERTREND": 1, "SSL": 2, "GANNHILO": 1, "UTBOT": 1, "RANGEFILTER": 1, "HALFTREND": 1, "TRENDMAGIC": 1, "BOSCHOCH": 2, "OTE": 2, "ALPHABETA": 1}
OTHER = {"WILLR": -50, "ROCR": 1, "ROCR100": 100, "WOODIESCCI": 0, "IBS": 0.5, "PERCENTB": 0.5}
LEVEL = {"SAR", "SAREXT", "VWAP", "VWAPBANDS", "WEEKVWAP", "MONTHVWAP", "RVWAP", "TWAP", "PIVOT", "PIVOTFIB", "WOODIE", "DEMARK", "DAYOPEN", "WEEKOPEN", "LINEARREG", "TSF",
         "MIDNIGHT", "VPROFILE", "DAYPROFILE", "MONTHOPEN"}
ZONES = {"ORDERBLOCK", "BREAKER", "FVGZONE", "IFVG", "REJECTION", "UNICORN", "MITIGATION", "OBVOLUME", "PROPULSION", "IMPLIEDFVG", "LIQVOID", "SUPPLYDEMAND"}
BREAKOUT = {"PREVDAY", "PREVWEEK", "SESSION", "OPENRANGE", "SWING", "ASIARANGE", "EQHL", "PREVMONTH", "MONDAYRANGE", "LONDONRANGE", "NYRANGE", "VOLUMEBAR", "ADRBANDS", "TRENDLINE",
            "SRLEVEL", "ANCHOREDVWAP"}

# How the families of packs/ are read: (kind, output numbers or level).
READ = {e.name: e.stance for e in PACKS.values() if e.stance}

# The rest of the first catalogue, read the same way.
MORE = {"HT_PHASOR": ("pair", 0, 1), "BARCOUNT": ("pair", 0, 1), "GAP": ("signed",), "ERI": ("signed",), "SI": ("signed",), "ROUNDNUMBER": ("signed",), "SKEW": ("signed",),
        "PVCORR": ("signed",), "HT_DCPHASE": ("value", 135), "RVIR": ("value", 50), "CG": ("rising",),
        "ATRBANDS": ("breakout", 0, 2), "CPR": ("level", 1), "FIBO": ("level", 1), "FIBOTARGET": ("level",), "STDVPROJ": ("level",), "MEDIAN": ("level",), "PERCENTILE": ("level",),
        "LINEARREG_INTERCEPT": ("level",), "EVWMA": ("level",), "AVGPRICE": ("level",), "MEDPRICE": ("level",), "TYPPRICE": ("level",), "WCLPRICE": ("level",), "ZIGZAG": ("signed", 1),
        "CAMARILLA": ("breakout", 1, 3), "DAYRANGE": ("breakout", 0, 1), "IBEXT": ("breakout", 0, 1), "ORBTARGETS": ("breakout", 0, 1), "ADRTARGET": ("breakout", 0, 1),
        "CE": ("breakout", 1, 0), "CKSP": ("breakout", 0, 1), "BPR": ("breakout", 0, 1), "LIQUIDITY": ("breakout", 0, 1), "NWOG": ("breakout", 0, 1), "NDOG": ("breakout", 0, 1),
        "FVGMIDDLE": ("breakout", 1, 0)}
OPPOSED = {"PLUS_DI": ("PLUS_DI", "MINUS_DI"), "MINUS_DI": ("PLUS_DI", "MINUS_DI"), "PLUS_DM": ("PLUS_DM", "MINUS_DM"), "MINUS_DM": ("PLUS_DM", "MINUS_DM")}

# What says when, not which way: only good to allow or forbid an entry. CLOCK gives the first and last value of a measure of time.
CLOCK = {"HOUR": (0, 23), "NYHOUR": (0, 23), "MINUTE": (0, 1439), "WEEKDAY": (0, 6), "MONTHDAY": (1, 31), "MONTH": (1, 12), "SESSIONID": (0, 3), "SINCEOPEN": (-570, 870),
         "SINCELONDON": (-480, 960), "MONTHEND": (0, 30), "QUARTER": (1, 4), "WEEKOFYEAR": (1, 53), "YEARDAY": (1, 366), "WEEKOFMONTH": (1, 5), "TRADINGDAY": (1, 23),
         "BAROFDAY": (1, 24), "FUNDINGTIME": (0, 480), "MOONPHASE": (0, 29)}
STATE = {"MARKETSTATE": (0, 2), "KILLZONE": (0, 4), "SILVERBULLET": (0, 3), "QUARTERS": (1, 4), "BETTERVOLUME": (0, 5), "MFCOLOR": (1, 4), "PVRANK": (1, 4)}
FLAG = {"NARROW", "INSIDE", "OUTSIDE", "NRINSIDE", "HADOJI", "INSIDECOUNT", "BARBWIRE", "HT_TRENDMODE", "MACROTIME", "INSIDEDAY", "NARROWDAY", "SQUEEZE", "WVFSIGNAL", "VOLDRY",
        "POCKETPIVOT", "TURNOFMONTH", "SANTARALLY", "OPEX", "QUADWITCH", "FIRSTFRIDAY", "OVERLAP", "LUNCHHOUR", "FIRSTHOUR", "POWERHOUR"}
GAUGE = {"HT_DCPERIOD", "ACPERIOD", "INSTPERIOD", "DIST52", "ATH", "SQUARE9", "DRAWDOWN", "RUNUP", "GAPFILL", "GATOR", "KYLE", "BETA", "CORREL", "KURTOSIS", "AUTOCORR", "ENTROPY",
         "ADF", "RUNSTEST", "MARKETFI", "VWAPCROSSES"}

# They speak on one bar and fall silent: two of them never fall on the same bar, so all but the first may be a few bars old.
MOMENT = {"MSS", "VOLIMBALANCE", "DISPLACEMENT", "SWEEP", "TURTLESOUP", "JUDAS", "CRT", "DELTADIV", "ABSORPTION", "CLIMAX", "NODEMAND", "PINBAR", "INSIDEBREAK", "FAKEY", "TWOBAR",
          "KEYREVERSAL", "THREEBAR", "DOUBLE", "HEADSHOULDERS", "TRIANGLE", "WEDGE", "ABCD", "FLAG", "BREAKRETEST", "RSIDIV", "HIDDENDIV", "MACDDIV", "STOCHDIV", "OBVDIV", "MFIDIV",
          "PULLBACK", "JUMP", "SPRING", "STOPVOLUME", "VOLUMEBREAK", *(n for n, k in READ.items() if k[0] == "moment")}
RECENT = 10


def _daily(base: str) -> tuple:
    """A reading that keeps the scale of its indicator is read around the same value, or by its slope when that indicator needs two curves."""
    kind = READ.get(base) or MORE.get(base) or ("",)
    if kind[0] in ("signed", "value"):
        return kind[:1] if kind[0] == "signed" else kind[:2]
    return ("value", 50) if base in FIFTY else ("value", OTHER[base]) if base in OTHER else ("signed",) if base in SIGNED else ("rising",)


for _n, (_b, _k, _) in derived.BASE.items():
    if _k == "DAY":
        READ[_n] = _daily(_b)
    elif _k == "RANK" and (_b in STRENGTH or _b in GAUGE):  # the rank of a measure without direction has none either
        del READ[_n]
        STRENGTH.add(_n)


FALLING = {n for n, (b, k, _) in derived.BASE.items() if b in derived.AGAINST and k not in derived.ARROWS}  # curves that go up when the price goes down


def _op(name, p, out=0, lag=0):
    x: dict = {"ind": name}
    if p:
        x["p"] = p
    if out:
        x["out"] = out
    if lag:
        x["lag"] = lag
    return x


def _mirror(a, b_up, b_down=None, cross=False):
    up, down = ("cross_up", "cross_down") if cross else (">", "<")
    return {"a": a, "op": up, "b": b_up}, {"a": a, "op": down, "b": b_up if b_down is None else b_down}


def stance(name: str, params: dict | None = None, cross: bool = False) -> tuple[dict, dict] | None:
    """(condition for up, condition for down), or None when the indicator has no direction."""
    pair = _stance(name, params, cross)
    return pair[::-1] if pair and name in FALLING else pair


def _stance(name, params, cross):
    i, p = CATALOG[name], dict(params or {})
    if i.group == "Pattern Recognition":
        x = _op(name, p)
        if name in NEUTRAL:
            return None
        if name == "CDLGRAVESTONEDOJI":  # always positive too, but it shows that high prices were refused
            return {"a": 0, "op": ">", "b": x}, {"a": 0, "op": "<", "b": x}
        return {"a": x, "op": ">", "b": 0}, {"a": x, "op": "<", "b": 0}
    if name in OPPOSED:  # two indicators made to be read together
        a, b = OPPOSED[name]
        return _mirror(_op(a, p), _op(b, p), cross=cross)
    if name == "TDSETUP":  # nine closes in a row on one side: the move is tired
        return {"a": _op(name, p), "op": "cross_up" if cross else ">", "b": 8}, {"a": _op(name, p, 1), "op": "cross_up" if cross else ">", "b": 8}
    if name == "FRACTAL":  # a low confirmed, a high confirmed
        return {"a": _op(name, p, 1), "op": ">", "b": 0}, {"a": _op(name, p), "op": ">", "b": 0}
    if name in READ or name in MORE:
        kind, *n = READ.get(name) or MORE[name]
        if kind in ("signed", "moment"):
            return _mirror(_op(name, p, *n), 0, cross=cross)
        if kind == "value":  # an oscillator around a level of its own
            return _mirror(_op(name, p, *n[1:]), n[0], cross=cross)
        if kind == "pair":
            return _mirror(_op(name, p, n[0]), _op(name, p, n[1]), cross=cross)
        if kind == "level":  # the price against a line
            return _mirror("close", _op(name, p, *n), cross=cross)
        if kind == "rising":
            return _mirror(_op(name, p, *n), _op(name, p, *(n or [0]), 10), cross=cross)
        if kind == "breakout":  # of a level already known at the bar before
            up, down = n or (0, 1)
            return {"a": "close", "op": "cross_up" if cross else ">", "b": _op(name, p, up, 1)}, {"a": "close", "op": "cross_down" if cross else "<", "b": _op(name, p, down, 1)}
        return None
    if name in PAIR:
        a, b = PAIR[name]
        return _mirror(_op(name, p, a), _op(name, p, b), cross=cross)
    if name in SIDE:
        return _mirror(_op(name, p, SIDE[name]), 0, cross=cross)
    if name == "PREMIUM":  # cheap half of the range to buy, dear half to sell
        return tuple(reversed(_mirror(_op(name, p), 50, cross=cross)))
    if name in ZONES:  # price comes back into a zone known at the bar before, and still valid
        return {"a": "low", "op": "cross_down" if cross else "<", "b": _op(name, p, 0, 1)}, {"a": "high", "op": "cross_up" if cross else ">", "b": _op(name, p, 3, 1)}
    if name in FIFTY:
        return _mirror(_op(name, p), 50, cross=cross)
    if name in OTHER:
        return _mirror(_op(name, p), OTHER[name], cross=cross)
    if name in SIGNED:
        return _mirror(_op(name, p), 0, cross=cross)
    if name in RISING:
        return _mirror(_op(name, p), _op(name, p, lag=10), cross=cross)
    if name == "GMMA":
        return _mirror(_op(name, p, 0), _op(name, p, 11), cross=cross)
    if name in BREAKOUT:  # a breakout of the level already known at the bar before
        return {"a": "close", "op": "cross_up" if cross else ">", "b": _op(name, p, 0, 1)}, {"a": "close", "op": "cross_down" if cross else "<", "b": _op(name, p, 1, 1)}
    if name in CHANNEL:
        return _mirror("close", _op(name, p, CHANNEL[name]), cross=cross)
    if name in LEVEL or i.group == "Overlap Studies" and len(i.outputs) == 1 and name not in ("ZIGZAG", "CPR"):
        return _mirror("close", _op(name, p), cross=cross)
    return None


def strength(name: str, params: dict | None = None, more: bool = True) -> dict | None:
    """Condition without direction: the measure is above (or below) its level of 10 bars ago."""
    if name not in STRENGTH:
        return None
    if name in DOJI:
        return {"a": _op(name, dict(params or {})), "op": ">" if more else "<", "b": 0 if more else 1}
    return {"a": _op(name, dict(params or {})), "op": ">" if more else "<", "b": _op(name, dict(params or {}), lag=10)}


def context(name: str, pick, params: dict | None = None) -> list[dict] | None:
    """Conditions on the moment or the state of the market, the same for a buy and a sale. `pick` is a random.Random: which hours, which state."""
    x = _op(name, dict(params or {}))
    if name in CLOCK:
        low, high = CLOCK[name]
        wide = max(1, round((high - low) * pick.choice([0.2, 0.35, 0.5])))
        a = pick.randint(low, high - wide)
        return [{"a": x, "op": ">", "b": a - 1}, {"a": x, "op": "<", "b": a + wide}]
    if name in STATE:
        k = pick.randint(*STATE[name])
        return [{"a": x, "op": ">", "b": k - 0.5}, {"a": x, "op": "<", "b": k + 0.5}]
    if name in FLAG:
        if pick.random() < 0.3:  # stay out while it is there
            return [{"a": x, "op": "<", "b": 0.5}]
        return [{"a": x, "op": ">", "b": 0.5, "within": pick.choice([1, 3, 5])}]
    if name in GAUGE:
        return [{"a": x, "op": pick.choice([">", "<"]), "b": _op(name, dict(params or {}), lag=10)}]
    return None


def role(name: str) -> str | None:
    """What a beginner can do with it: "direction" says buy or sell, "strength" only allows or forbids an entry."""
    return "direction" if stance(name) else "strength" if name in STRENGTH else None


def recent(conds: list[dict]) -> list[dict]:
    """Gives a few bars to every one-bar signal that has to agree with another one."""
    out, seen = [], False
    for c in conds:
        name = next((x["ind"] for x in (c["a"], c["b"]) if isinstance(x, dict)), None)
        flash = name in MOMENT or name in CATALOG and CATALOG[name].group == "Pattern Recognition"
        out.append({**c, "within": RECENT} if flash and seen else c)
        seen = seen or flash or c["op"].startswith("cross")
    return out


def combine(items: list[dict], direction: str = "both", stop: float = 2, target: float = 3) -> dict:
    """Strategy from a short list of indicators: the first one that gives a direction triggers, the others must agree."""
    from .strategy import make, validate
    long, short, flip = [], [], None
    for x in items:
        name, p = x["name"], {k: v for k, v in (x.get("params") or {}).items()}
        if name not in CATALOG or not role(name):
            raise ValueError(f"{name} gives no direction and measures no strength: choose another one")
        if role(name) == "strength":
            up = down = strength(name, p)
        else:
            up, down = stance(name, p, cross=flip is None and CATALOG[name].group != "Pattern Recognition")
            flip = flip or (up, down)
        long.append(up)
        short.append(down)
    long, short = recent(long), recent(short)
    if flip is None:
        raise ValueError("add at least one indicator that says buy or sell, such as a moving average or the MACD")
    spec = make("Recette", " + ".join(" ".join([x["name"], *(f"{v:g}" for v in list((x.get("params") or {}).values())[:3])]) for x in items)[:100],
                [] if direction == "short" else long, [] if direction == "long" else short,
                [flip[1]] if direction == "long" and not stop and not target else None, [flip[0]] if direction == "short" and not stop and not target else None, stop, target)
    validate(spec)
    return spec
