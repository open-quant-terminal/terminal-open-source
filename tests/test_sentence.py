import json

import numpy as np
import pytest

from openterminal.derived import BASE
from openterminal.indicators import CATALOG, Cache
from openterminal.sentence import read
from openterminal.stance import stance, strength
from openterminal.strategy import run, signals

from .conftest import YEARS

CASES = [  # sentence, market, timeframe, words expected in the rules, stop, target
    ("Crée-moi une stratégie en 5 minutes sur le Nasdaq avec un MACD et une moyenne mobile 50", "nasdaq", "5m", ["MACD", "SMA", 50], 2, 3),
    ("MACD + EMA 200 sur le bitcoin en 1h, stop 1.5 ATR, objectif 3 ATR", "btc", "1h", ["MACD", "EMA", 200], 1.5, 3),
    ("juste une stratégie sur le Nasdaq", "nasdaq", None, ["MACD", "EMA"], 2, 3),
    ("croisement EMA 20 et EMA 50 sur l'or en 15 min", "gold", "15m", ["EMA", 20, 50, "cross_up"], 2, 3),
    ("croisement de moyennes mobiles 10/30 eurusd h4", "eurusd", "4h", ["SMA", 10, 30, "cross_up"], 2, 3),
    ("achète quand le RSI 14 est sous 25 sur ethereum en 30 minutes, ratio 2", "eth", "30m", ["RSI", 25, 75], 2, 4),
    ("bollinger 20 2.5 retour à la moyenne sur le S&P daily", "sp500", "1d", ["BBANDS", 2.5], 2, 3),
    ("cassure du plus haut de la veille sur le dax en 15m, stop de 2 atr", "dax", "15m", ["PREVDAY"], 2, 3),
    ("supertrend 10 3 avec ADX > 20 sur solana m15", "sol", "15m", ["SUPERTREND", "ADX", 20], 2, 3),
    ("Create a 5 minute breakout strategy on the Nasdaq", "nasdaq", "5m", ["OPENRANGE", "EMA"], 2, 3),
    ("Buy when RSI below 30 and price above the 200 moving average on Apple, hourly, no stop", "apple", "1h", ["RSI", 30, "SMA", 200], 0, 0),
    ("stochastique 14 3 3 en survente avec ema 100 sur gbpusd en 1 heure", "gbpusd", "1h", ["STOCH", 14, "EMA", 100], 2, 3),
    ("ichimoku et vwap sur tesla 1h", "tesla", "1h", ["ICHIMOKU", "VWAP"], 2, 3),
    ("QQE avec HALFTREND sur btc 4h", "btc", "4h", ["QQE", "HALFTREND"], 2, 3),
    ("LAGUERRERSI et DECYCLER 80 sur l'or 1h", "gold", "1h", ["LAGUERRERSI", "DECYCLER", 80], 2, 3),
    ("scalping cassure du range d'ouverture sur nq", "nasdaq", "5m", ["OPENRANGE"], 2, 3),
]


@pytest.mark.parametrize("text,market,tf,words,sl,tp", CASES, ids=[c[0][:40] for c in CASES])
def test_sentences(text, market, tf, words, sl, tp, bars):
    r = read(text)
    assert (r["market"], r["tf"]) == (market, tf), r
    rules = json.dumps([r["spec"][k] for k in ("long", "short")])
    for w in words:
        assert str(w) in rules, (w, rules)
    assert (r["spec"]["sl_atr"], r["spec"]["tp_atr"]) == (sl, tp)
    run(r["spec"], Cache(bars))


def test_a_beginner_strategy_really_trades(cache):
    r = read("MACD avec une moyenne mobile 50")
    s = r["spec"]
    assert s["long"][0]["op"] == "cross_up" and s["long"][1] == {"a": "close", "op": ">", "b": {"ind": "SMA", "p": {"timeperiod": 50}}}
    assert len(run(s, cache).trades) > 20


def test_direction_and_hours():
    a = read("RSI sous 30 sur le nasdaq en 5 minutes, uniquement à l'achat, entre 15h30 et 18h")["spec"]
    assert not a["short"] and a["exit_long"] and {"ind": "HOUR"} == a["long"][1]["a"] and a["long"][1]["b"] == 15.49
    b = read("supertrend sur btc 1h short only")["spec"]
    assert not b["long"] and b["exit_short"][0]["op"] == "cross_up"
    c = read("macd nasdaq 5 min session de new york")["spec"]
    assert c["long"][-1] == {"a": {"ind": "NYHOUR"}, "op": "<", "b": 16}


def test_french_words_are_not_indicators():
    r = read("si le prix casse la moyenne mobile 100, acheter ; ma stratégie est à moi")
    assert r["used"] == ["SMA 100"]


def test_nothing_understood_still_gives_a_checked_strategy_and_says_so():
    r = read("bonjour")
    assert r["picked"] and r["notes"] and r["market"] is None
    with pytest.raises(ValueError):
        read("  ")
    with pytest.raises(ValueError, match="MACD"):
        read("KURTOSIS")


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_stances_are_mirrored(name, cache, long, gappy):
    pair = stance(name)
    if pair is None:
        assert strength(name) is None or strength(name)["op"] == ">"
        return
    rules, base = {"long": [pair[0]], "short": [pair[1]]}, BASE.get(name, (name,))[0]
    up, _, _ = signals(rules, cache)
    assert set(np.unique(up)) <= {-2, -1, 0, 1, 2}
    # needs gaps, a year of history or a rare shape, which 3000 random bars do not hold
    rare = {"VOLIMBALANCE", "GAP", "GAPGO", "ISLAND", "OOPS", "DEEPCRAB", "FIVEZERO", "GARTLEY", "CRAB", "BUTTERFLY", "HOLYGRAIL", "MONTHCAMARILLA", *YEARS}
    if name != base:  # a rarer event than the one it is made on: more bars, with jumps
        up = np.concatenate([up, signals(rules, long)[0], signals(rules, gappy)[0]])
    if CATALOG[base].group != "Pattern Recognition" and base not in rare:
        assert (up > 0).any(), name
        assert (up < 0).any() or base in ("DOUBLESEVEN", "TURNTUESDAY", "VCP"), name  # published for buying only


def test_every_indicator_can_be_asked_by_name(cache):
    for name, i in CATALOG.items():
        if i.group == "Time" or (stance(name) is None and strength(name) is None and name not in ("SQUEEZE", "CDLDOJI")):
            continue
        r = read(f"une strategie avec {name} sur btc")
        assert name in json.dumps(r["spec"]), name
        run(r["spec"], cache)


@pytest.mark.parametrize("text, name", [
    ("divergence RSI sur l'or en 15 minutes", "RSIDIV"), ("double creux sur le bitcoin", "DOUBLE"), ("cassure et retest sur l'eurusd", "BREAKRETEST"),
    ("épaule tête épaule sur l'or", "HEADSHOULDERS"), ("inside bar breakout on gold", "INSIDEBREAK"), ("cassure du range du lundi sur le bitcoin", "MONDAYRANGE"),
    ("divergence cachée du RSI", "HIDDENDIV"), ("divergence delta sur le nasdaq", "DELTADIV")])
def test_words_of_price_action(text, name):
    assert read(text)["used"] == [name]


def test_a_stop_in_atr_is_not_a_filter():
    assert read("RSI 14 sous 30 sur le bitcoin, stop 2 ATR")["used"] == ["RSI 14"]
