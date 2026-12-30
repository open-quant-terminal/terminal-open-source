"""Turns a French or English sentence into a strategy, without any AI and without network.

It looks for known words: a market, a timeframe, indicators with their numbers, levels, stop, target, hours, style.
What it understood is returned next to the strategy, so that the user can check it. It never invents a result.
"""
from __future__ import annotations

import re
import unicodedata
from functools import cache

from .aliases import WORDS
from .indicators import CATALOG
from .markets import MARKETS
from .stance import CHANNEL, STRENGTH, role, stance, strength
from .strategy import cond, ind, make, validate

NUM = r"(\d+(?:\.\d+)?)"
SEP = r"[\s(]*(?:de|a|sur|of|periode|period|length|=|:)?[\s(]*"
AVERAGES = [(r"(?:moyennes? mobiles? )?exponentielles?|\bema\b|\bmme\b|exponential(?: moving average)?", "EMA"), (r"\bwma\b|ponderee|weighted moving average", "WMA"),
            (r"\bhma\b|\bhull\b", "HMA"), (r"\bkama\b", "KAMA"), (r"\bvwma\b", "VWMA"), (r"\btema\b", "TEMA"), (r"\bdema\b", "DEMA"),
            (r"\bsma\b|\bmm\s?(?=\d)|moyennes? mobiles?(?: simples?)?|moving averages?|\bmoyennes?(?= \d)", "SMA")]
NAMES = [  # words people use, catalogue name, name of the first numbers that follow
    (r"divergences? cachees?(?: (?:du |de )?rsi)?|hidden (?:rsi )?divergences?", "HIDDENDIV", ()), (r"divergences? (?:du |de |sur le )?macd|macd divergences?", "MACDDIV", ()),
    (r"divergences? (?:du |de |sur le )?stoch\w*|stoch\w* divergences?", "STOCHDIV", ()), (r"divergences? (?:du |de |d.|sur l.)?obv|obv divergences?", "OBVDIV", ()),
    (r"divergences? (?:du |de |sur le )?mfi|mfi divergences?", "MFIDIV", ()),
    (r"divergences? (?:du |de |sur le )?rsi|rsi divergences?|divergences?(?! (?:de |du )?delta)(?<!delta divergence)", "RSIDIV", ()),
    (r"pin ?bars?", "PINBAR", ()), (r"inside ?bars?|bougies? interieures?", "INSIDEBREAK", ()), (r"\bfakey\b", "FAKEY", ()), (r"doubles? (?:creux|sommets?|bottoms?|tops?)", "DOUBLE", ()),
    (r"(?:epaules?[- ])?tetes?[- ]epaules?|head and shoulders", "HEADSHOULDERS", ()), (r"\btriangles?\b", "TRIANGLE", ()), (r"\bbiseaux?\b|\bwedges?\b", "WEDGE", ()),
    (r"\bdrapeaux?\b|\bflags?\b", "FLAG", ()), (r"ab ?= ?cd|\babcd\b", "ABCD", ()), (r"cassure (?:et|puis|\+) ?(?:retest|retour)|break (?:and|&) retest|\bretest\b", "BREAKRETEST", ()),
    (r"lignes? de tendance|(?<!_)trend ?lines?", "TRENDLINE", ()), (r"supports? (?:et|and) (?:resistances?)|\bs/r\b", "SRLEVEL", ()), (r"\bspring\b|\bupthrust\b|wyckoff", "SPRING", ()),
    (r"candle range theory|\bcrt\b", "CRT", ()), (r"\bcisd\b|change in state of delivery", "CISD", ()), (r"rejection blocks?", "REJECTION", ()),
    (r"range (?:du |de )?lundi|monday(?:'s)? range", "MONDAYRANGE", ()), (r"range (?:de )?londres|london(?: session)? range", "LONDONRANGE", ()),
    (r"pull ?backs?|repli sur (?:la|sa) moyenne", "PULLBACK", ("n",)), (r"biais (?:du jour|journalier|quotidien)|daily bias", "DAYBIAS", ()),
    (r"(?:cassure|breakout) (?:avec|with|sur) (?:du |gros )?volume", "VOLUMEBREAK", ()), (r"plus (?:haut|bas) du mois (?:precedent|dernier)|previous month", "PREVMONTH", ()),
    (r"\bmacd\b", "MACD", ("fastperiod", "slowperiod", "signalperiod")), (r"stoch(?:astique|astic)?\s?rsi", "STOCHRSI", ()), (r"\brsi\b", "RSI", ("timeperiod",)),
    (r"\bstoch(?:astique|astic)?\b(?!\s?rsi)", "STOCH", ("fastk_period", "slowk_period", "slowd_period")),
    (r"bollinger|\bbb\b", "BBANDS", ("timeperiod", "dev")), (r"\bkeltner\b", "KELTNER", ("n", "mult")), (r"\bdonchian\b", "DONCHIAN", ("n",)), (r"\bichimoku\b|\bnuage\b", "ICHIMOKU", ()),
    (r"super\s?trend", "SUPERTREND", ("n", "mult")), (r"parabolic|parabolique|\bsar\b", "SAR", ()), (r"\badx\b", "ADX", ("timeperiod",)), (r"\bcci\b", "CCI", ("timeperiod",)),
    (r"williams|%r\b", "WILLR", ("timeperiod",)), (r"\bmfi\b|money flow", "MFI", ("timeperiod",)), (r"\bobv\b", "OBV", ()), (r"\bvwap\b", "VWAP", ()),
    (r"\baroon\b", "AROON", ("timeperiod",)), (r"\btrix\b", "TRIX", ("timeperiod",)), (r"\broc\b", "ROC", ("timeperiod",)), (r"\bmomentum\b", "MOM", ("timeperiod",)),
    (r"z-?\s?score", "ZSCORE", ("n",)), (r"half\s?trend", "HALFTREND", ()), (r"ut\s?bot", "UTBOT", ("n", "mult")), (r"\bqqe\b", "QQE", ()), (r"\bssl\b", "SSL", ("n",)),
    (r"range filter|filtre de range", "RANGEFILTER", ()), (r"points? pivots?|pivot points?|\bpivots?\b", "PIVOT", ()), (r"alligator", "ALLIGATOR", ()), (r"vortex", "VORTEX", ()),
    (r"opening range|\borb\b|range d.ouverture|premieres? minutes", "OPENRANGE", ()), (r"heikin", "HA", ()), (r"squeeze", "SQUEEZE", ()),
    (r"(?:haut|bas|plus haut|plus bas|high|low)s? (?:de la veille|du jour precedent|of the previous day)|previous day|\bveille\b", "PREVDAY", ()),
    (r"order ?blocks?", "ORDERBLOCK", ()), (r"\bbreaker(?: blocks?)?", "BREAKER", ()), (r"(?:inversion|inverse[ed]?) (?:fair value gaps?|fvg)|\bifvg\b", "IFVG", ()),
    (r"\bchoch\b|change of character|changement de caractere", "BOSCHOCH", ()), (r"\bmss\b|market structure shift", "MSS", ()), (r"turtle soup", "TURTLESOUP", ()),
    (r"prises? de liquidite|balayages?(?: de liquidite)?|(?:liquidity )?sweeps?|chasses? aux stops|stop hunts?", "SWEEP", ()), (r"judas(?: swing)?", "JUDAS", ()),
    (r"range asiatique|asian? range|session asiatique|asian session", "ASIARANGE", ()), (r"optimal trade entry|\bote\b", "OTE", ()), (r"displacement|bougie de deplacement", "DISPLACEMENT", ()),
    (r"divergences? (?:de |du )?delta|delta divergence", "DELTADIV", ()), (r"\bcvd\b|delta cumule|cumulative (?:volume )?delta", "CVDROLL", ("n",)),
    (r"absorption", "ABSORPTION", ()), (r"order ?flow|flux d.ordres", "CVDROLL", ("n",)), (r"volume profile|profil de volume|\bpoc\b", "VPROFILE", ("n",)),
    (r"fair value gap|\bfvg\b", "FVG", ()), (r"cassure de structure|structure break|\bbos\b", "STRUCTURE", ()), (r"avalement|engulfing", "CDLENGULFING", ()), (r"\bdoji\b", "CDLDOJI", ()),
    (r"marteau|\bhammer\b", "CDLHAMMER", ()), (r"etoile filante|shooting star", "CDLSHOOTINGSTAR", ()), (r"\batr\b(?=.{0,20}(?:monte|hausse|eleve|rising|high))", "ATR", ("timeperiod",)),
    (r"volume (?:eleve|fort|important|inhabituel)|(?:high|strong|unusual) volume|gros volumes?", "VOLUMEZ", ("n",)),
]
BANDS = {"RSI": (30, 70, 50), "MFI": (20, 80, 50), "STOCH": (20, 80, 50), "STOCHRSI": (20, 80, 50), "CCI": (-100, 100, 0), "WILLR": (-80, -20, -50), "ZSCORE": (-2, 2, 0),
         "LAGUERRERSI": (20, 80, 50), "RMI": (30, 70, 50)}
COMMON = {"BODY", "INSIDE", "OUTSIDE", "MONTH", "MINUTE", "HOUR", "RATING", "SWING", "SESSION", "STREAK", "NARROW", "WIDTH", "WEEKDAY", "MEDIAN", "SKEW", "BETA", "FRACTAL", "ENTROPY",
          "PREMIUM", "EFFORT", "MIDNIGHT", "LIQUIDITY", "DELTA", "CORWIN", "KYLE",
          "DOUBLE", "JUMP", "FLAG", "REJECTION", "DRAWDOWN", "SPRING", "TRIANGLE", "WEDGE", "CAMPAIGN", "TRENDLINE", "PULLBACK", "QUARTERS"}
UNDER = r"(?:<|sous|en dessous de|inferieur a|below|under|less than|descend sous|passe sous)"
OVER = r"(?:>|au[- ]dessus de|superieur a|above|over|more than|depasse|monte au[- ]dessus de|passe au[- ]dessus de)"
UNITS = [(r"(?:minutes?|mins?|mn|m)", 1), (r"(?:heures?|hours?|h)", 60), (r"(?:jours?|days?|j|d)", 1440)]
STEPS = {1: "1m", 5: "5m", 15: "15m", 30: "30m", 60: "1h", 240: "4h", 1440: "1d"}


def plain(text: str) -> str:
    s = unicodedata.normalize("NFD", text.lower().replace("’", "'").replace(",", "."))
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def timeframe(s: str) -> tuple[str | None, str]:
    """The timeframe, and the sentence without it so that its number is not read as a period."""
    m = re.search(r"\b([mhd])(1|5|15|30|4)\b", s)
    if m:
        size = int(m[2]) * {"m": 1, "h": 60, "d": 1440}[m[1]]
        if size in STEPS:
            return STEPS[size], s[:m.start()] + " " + s[m.end():]
    for unit, k in UNITS:
        for m in re.finditer(rf"\b(\d+)[ -]?{unit}\b", s):
            if int(m[1]) * k in STEPS and not re.search(r"(?:\b(?:premieres?|first|entre|between|et|and|de|to)|\d ?h?\d* ?(?:a|-))\s*$", s[:m.start()]):
                return STEPS[int(m[1]) * k], s[:m.start()] + " " + s[m.end():]
    for word, tf in ((r"\bjournali(?:er|ere)|\bdaily\b|en jour\b", "1d"), (r"\bhoraire|\bhourly\b|une heure", "1h"), (r"\bscalp", "5m"), (r"\bintraday\b", "15m"), (r"\bswing trad", "4h")):
        if re.search(word, s):
            return tf, s
    return None, s


def market(s: str) -> tuple[str | None, str]:
    best = None
    for m in MARKETS.values():
        for w in m.words:
            hit = re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", s)
            if hit and (best is None or len(w) > best[0]):
                best = (len(w), m.id, hit)
    return (best[1], s[:best[2].start()] + " " + s[best[2].end():]) if best else (None, s)


def _numbers(s: str, at: int, names: tuple[str, ...]) -> tuple[list[float], int]:
    out = []
    for _ in names:
        m = re.match((SEP if not out else r"[\s,;/)-]+(?:et |and )?") + NUM + r"(?!\s?(?:%|atr|min|h\b|x\b))", s[at:])
        if not m:
            break
        out.append(float(m[1]))
        at += m.end()
    return out, at


def _cast(name: str, p: dict) -> dict:
    return {k: type(CATALOG[name].params[k])(v) for k, v in p.items() if k in CATALOG[name].params}


TOO_WIDE = r"croisements? de|moving average cross|ma cross|mean reversion|retour a la moyenne|suivi de tendance|trend following"  # an idea, not one indicator


@cache
def _phrases() -> list[tuple[str, str]]:
    """The usual names of the indicators this file does not already know ("golden cross", "cup and handle"), longest first."""
    known, out = {x[1] for x in (*AVERAGES, *NAMES)}, {}
    for name, words in WORDS.items():
        if name in CATALOG and name not in known and role(name):
            for w in (*(x.strip() for x in words.split(",")), CATALOG[name].label, name):
                w = plain(w).strip()
                if (" " in w and len(w) >= 7 or w == name.lower() and len(w) >= 8 and name not in COMMON) and not re.match(TOO_WIDE, w):
                    out.setdefault(w, name)
    return sorted(out.items(), key=lambda x: -len(x[0]))


def _find(raw: str, s: str) -> list[dict]:
    """Indicators in the order of the sentence, each with its numbers and the position in the text."""
    found: list[dict] = []
    taken = [False] * len(s)

    def free(a, b):
        ok = not any(taken[a:b])
        taken[a:b] = [True] * (b - a)
        return ok
    for phrase, name in _phrases():
        m = re.search(rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])", s) if phrase in s else None
        if m and free(*m.span()):
            keys = tuple(CATALOG[name].params)[:2]
            nums, end = _numbers(s, m.end(), keys)
            found.append({"name": name, "p": _cast(name, dict(zip(keys, nums, strict=False))), "at": m.start(), "end": end})
    for pat, name in AVERAGES:
        for m in re.finditer(pat, s):
            if free(*m.span()):
                nums, end = _numbers(s, m.end(), ("a", "b"))
                before = re.search(r"\b(\d+)[ -]?(?:periods?|periodes?|day|bar)?[ -]?$", s[:m.start()])
                if not nums and before and before[1] != "0":
                    nums = [float(before[1])]
                taken[m.end():end] = [True] * (end - m.end())
                key = "n" if "n" in CATALOG[name].params else "timeperiod"
                for k in nums or [None]:
                    found.append({"name": name, "p": {key: int(max(2, k))} if k else {key: 50}, "at": m.start(), "end": end, "average": True, "given": bool(k)})
    for pat, name, keys in NAMES:
        m = re.search(pat, s)
        if m and free(*m.span()):
            nums, end = _numbers(s, m.end(), keys)
            p = dict(zip(keys, nums, strict=False))
            if "dev" in p:
                p["nbdevup"] = p["nbdevdn"] = p.pop("dev")
            if name in BANDS and len(p) == 1 and re.match(r".{0,3}(?:sous|<|>)", s[m.end():]):
                p = {}
            found.append({"name": name, "p": _cast(name, p), "at": m.start(), "end": end})
    have = {f["name"] for f in found}
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_]+", raw):  # any other catalogue name, written as such
        w = m[0].upper()
        if w == "ATR" and re.search(r"\d\s*$|stop[^.;]{0,20}$", raw[:m.start()], re.I):  # "stop 2 ATR" is a distance, not a filter
            continue
        if w in CATALOG and w not in have and (m[0].isupper() or len(w) >= 5 and w not in COMMON) and CATALOG[w].group != "Time":
            have.add(w)
            k = plain(raw[:m.start()])
            at = len(k)
            if at < len(s) and not any(taken[at:at + len(w)]):
                keys = tuple(CATALOG[w].params)[:2]
                nums, end = _numbers(s, min(at + len(w), len(s)), keys)
                found.append({"name": w, "p": _cast(w, dict(zip(keys, nums, strict=False))), "at": at, "end": end})
    return sorted(found, key=lambda f: f["at"])


def _level(s: str, f: dict) -> tuple[str, float] | None:
    part = s[f["end"]:f["end"] + 60]
    for words, side in ((UNDER, "<"), (OVER, ">")):
        m = re.match(rf"[^.;]{{0,25}}?{words} (?:les? |the )?(-?\d+(?:\.\d+)?)", part)
        if m:
            return side, float(m[1])
    return None


def read(text: str, lang: str = "fr") -> dict:
    if not text.strip():
        raise ValueError("write a sentence first")
    fr = lang != "en"

    def say(a, b):
        return a if fr else b
    raw = text[:2000]
    s = plain(raw)
    notes: list[str] = []
    tf, s2 = timeframe(s)
    where, s2 = market(s2)
    found = _find(raw if len(s2) == len(s) else s2.upper() if raw.isupper() else _keep_names(raw, s2), s2)
    trend = re.search(r"tendance|\btrend|suivi", s2)
    fade = re.search(r"retour (?:a|vers) la moyenne|mean.?reversion|contre.?tendance|rebond|surachat|survente|oversold|overbought|reversal|retournement|fade", s2)
    burst = re.search(r"cassure|breakout|\bbreak|casse|franchi", s2)
    picked = not found
    if picked:
        intraday = tf in ("1m", "5m", "15m", "30m")
        us = where in ("nasdaq", "sp500", "dow", "russell")
        if fade:
            found = [{"name": "BBANDS", "p": {"timeperiod": 20}}, {"name": "RSI", "p": {"timeperiod": 14}}]
        elif burst:
            found = [{"name": "OPENRANGE", "p": {}} if intraday and us else {"name": "DONCHIAN", "p": {"n": 20}}, {"name": "EMA", "p": {"timeperiod": 100}, "average": True}]
        else:
            found = [{"name": "MACD", "p": {}}, {"name": "EMA", "p": {"timeperiod": 100}, "average": True}]
        for f in found:
            f.update(at=0, end=len(s2), given=True)
        notes.append(say("Aucun indicateur nommé : j'en ai choisi deux classiques.", "No indicator named: I picked two classic ones."))

    long, short, xl, xs = [], [], [], []

    def add(up, down):
        long.append(up)
        short.append(down)
    averages = [f for f in found if f.get("average")]
    others = [f for f in found if not f.get("average")]
    used = []
    if len(averages) >= 2:
        a, b = sorted(averages[:2], key=lambda f: next(iter(f["p"].values())))
        if a["p"] == b["p"] and a["name"] == b["name"]:
            a["p"], b["p"] = {k: 20 for k in a["p"]}, {k: 50 for k in b["p"]}
        x, y = ind(a["name"], **a["p"]), ind(b["name"], **b["p"])
        cross = not others or bool(re.search(r"crois|cross", s2))
        add(cond(x, "cross_up" if cross else ">", y), cond(x, "cross_down" if cross else "<", y))
        used += [_label(a), _label(b)]
        averages = averages[2:]
    trigger = bool(long) and long[0]["op"].startswith("cross")
    for f in others:
        name, p = f["name"], f["p"]
        lv = _level(s2, f)
        if name in BANDS and (lv or fade):
            lo, hi, mid = BANDS[name]
            x = ind(name, **p)
            if lv and (lv[0] == "<") == (lv[1] <= mid):  # buy low, sell high
                lo, hi = (lv[1], 2 * mid - lv[1]) if lv[0] == "<" else (2 * mid - lv[1], lv[1])
                add(cond(x, "<", lo), cond(x, ">", hi))
                xl.append(cond(x, ">", mid))
                xs.append(cond(x, "<", mid))
            elif lv:
                up = lv[1] if lv[0] == ">" else 2 * mid - lv[1]
                add(cond(x, ">", up), cond(x, "<", 2 * mid - up))
            else:
                add(cond(x, "<", lo), cond(x, ">", hi))
                if not xl:
                    xl.append(cond(x, ">", mid))
                    xs.append(cond(x, "<", mid))
        elif name in CHANNEL:
            top, mid, low = (ind(name, i, 1 if name == "DONCHIAN" else 0, **p) for i in range(3))
            if burst or name == "DONCHIAN" or trend:
                add(cond("close", ">", top), cond("close", "<", low))
            else:
                add(cond("close", "<", low), cond("close", ">", top))
            if not xl:
                a, b = (cond("close", "<", mid), cond("close", ">", mid)) if long[-1]["op"] == ">" else (cond("close", ">", mid), cond("close", "<", mid))
                xl.append(a)
                xs.append(b)
        elif name in STRENGTH:
            c = cond(ind(name, **p), lv[0], lv[1]) if lv else cond(ind(name, **p), ">", {"ADX": 25, "VOLUMEZ": 1}[name]) if name in ("ADX", "VOLUMEZ") else strength(name, p)
            add(c, c)
        elif name == "SQUEEZE":
            c = cond(ind(name, 0, 1, **p), ">", 0.5)
            add(c, c)
        elif name == "CDLDOJI":
            c = cond(ind(name, **p), ">", 0)
            add(c, c)
        elif lv and len(CATALOG[name].outputs) == 1 and not CATALOG[name].overlay:
            x = ind(name, **p)
            add(cond(x, lv[0], lv[1]), cond(x, "<" if lv[0] == ">" else ">", -lv[1]))
        else:
            pair = stance(name, p, cross=not trigger and not found[0].get("average"))
            if pair is None:
                notes.append(say(f"{name} ne donne pas de sens d'achat ou de vente : ignoré.", f"{name} has no buy or sell direction: ignored."))
                continue
            add(*pair)
            trigger = True
        used.append(_label(f))
    for f in averages:
        x = ind(f["name"], **f["p"])
        way = ("cross_up", "cross_down") if not long else (">", "<")
        add(cond("close", way[0], x), cond("close", way[1], x))
        used.append(_label(f))
        if not f.get("given"):
            notes.append(say(f"Période de la moyenne non précisée : {next(iter(f['p'].values()))}.", f"No period given for the average: {next(iter(f['p'].values()))}."))
    if not long:
        raise ValueError(say("Je n'ai pas trouvé d'indicateur que je sais utiliser. Essaie : MACD avec une moyenne mobile 50 sur le Nasdaq en 15 minutes.",
                             "I found no indicator I can use. Try: MACD with a 50 moving average on the Nasdaq, 15 minutes."))

    zone, hours = "NYHOUR", None
    m = re.search(r"(?:entre|between|de|from) (\d{1,2}) ?h?(\d{2})? ?(?:et|and|a|to|-) (\d{1,2}) ?h(\d{2})?|between (\d{1,2}) and (\d{1,2})", s)
    if m and (m[1] or m[5]):
        zone = "NYHOUR" if re.search(r"new.?york|\bny\b", s) else "HOUR"
        hours = (int(m[1] or m[5]) + int(m[2] or 0) / 60, int(m[3] or m[6]) + int(m[4] or 0) / 60)
    elif re.search(r"(?:session|seance|ouverture|heures?) (?:de |us|americaine)?(?:new.?york|us\b|americaine)|new york session|us session", s):
        hours = (9.5, 16)
    elif re.search(r"(?:session|seance) de londres|london session", s):
        zone, hours = "HOUR", (7, 16)
    if hours and tf not in ("1d", "4h"):
        inside = [cond(ind(zone), ">", round(hours[0] - 0.01, 2)), cond(ind(zone), "<", hours[1])] if hours[0] < hours[1] else [cond(ind(zone), ">", hours[0])]
        long += inside
        short += inside
        clock = say("New York", "New York") if zone == "NYHOUR" else "UTC"
        notes.append(say(f"Entrées entre {_hm(hours[0])} et {_hm(hours[1])}, heure {clock}.", f"Entries between {_hm(hours[0])} and {_hm(hours[1])}, {clock} time."))

    sl, tp = 2.0, 3.0
    m = re.search(rf"(?:stop|\bsl\b)(?:[- ]loss)?[^.;\d]{{0,20}}{NUM} ?(?:x ?)?(atr|%|points?|pips?)?", s2)
    given = m is not None
    if re.search(r"sans stop|no stop|without (?:a )?stop", s2):
        sl = tp = 0.0
    elif m and m[2] not in ("%", "point", "points", "pip", "pips"):
        sl = float(m[1])
    elif m:
        given = False
        notes.append(say("Le stop se règle en ATR ici, pas en % ni en points : 2 ATR mis par défaut.", "The stop is set in ATR here, not in % or points: 2 ATR used."))
    m = re.search(rf"(?:objectif|target|take.?profit|\btp\b|gain)[^.;\d]{{0,20}}{NUM} ?(?:x ?)?(atr|%|points?|pips?)?", s2)
    r = re.search(rf"(?:ratio|\brr\b|risk.?reward|rendement.?risque)[^.;\d]{{0,20}}(?:1 ?[:/] ?)?{NUM}", s2)
    if r and sl:
        tp = sl * float(r[1])
    elif m and m[2] not in ("%", "point", "points", "pip", "pips"):
        tp = float(m[1])
    elif sl:
        tp = round(sl * 1.5, 2)
    if re.search(r"sans objectif|no target|sans take", s2):
        tp = 0.0
    if not given and sl:
        notes.append(say("Stop et objectif par défaut : 2 ATR et 3 ATR." if tp == 3 else f"Stop par défaut : 2 ATR. Objectif : {tp:g} ATR.",
                         "Default stop and target: 2 ATR and 3 ATR." if tp == 3 else f"Default stop: 2 ATR. Target: {tp:g} ATR."))

    only_long = re.search(r"(?:long|achats?|buy)s? (?:only|seulement|uniquement)|(?:seulement|uniquement|que|only)(?: a| l| des| du)*['\s]*(?:l'|les )?(?:long|achat|buy)", s2)
    only_short = re.search(r"(?:short|ventes?|sell)s? (?:only|seulement|uniquement)|(?:seulement|uniquement|que|only)(?: a| la| des| du)*\s*(?:short|vente|sell)", s2)
    if only_long:
        short, xl = [], xl or [_opposite(long[0])]
    if only_short:
        long, xs = [], xs or [_opposite(short[0])]
    where_label = MARKETS[where].label if where else ""
    name = " + ".join(dict.fromkeys(used))[:80] or "Strategy"
    from .stance import recent
    long, short = recent(long), recent(short)
    spec = make("Phrase", " · ".join(x for x in (name, where_label, tf or "") if x), long, short, xl if long else None, xs if short else None, min(sl, 100), min(tp, 100))
    validate(spec)
    return {"spec": spec, "market": where, "tf": tf, "notes": notes, "used": list(dict.fromkeys(used)), "picked": picked}


def _keep_names(raw: str, s: str) -> str:
    """The shortened sentence with the capitals of the original, needed to tell the indicator SI from the French word."""
    caps = {plain(w): w for w in re.findall(r"[A-Za-z][A-Za-z0-9_]+", raw)}
    return re.sub(r"[a-z][a-z0-9_]+", lambda m: caps.get(m[0], m[0]) if len(caps.get(m[0], m[0])) == len(m[0]) else m[0], s)


def _hm(x: float) -> str:
    return f"{int(x)}h{round(x % 1 * 60):02d}" if x % 1 else f"{int(x)}h"


def _label(f: dict) -> str:
    v = [f"{x:g}" for x in f["p"].values()]
    return f["name"] + (" " + "/".join(dict.fromkeys(v)) if v else "")


def _opposite(c: dict) -> dict:
    return {**c, "op": {">": "<", "<": ">", "cross_up": "cross_down", "cross_down": "cross_up"}[c["op"]]}
