"""MQL5 Expert Advisor."""
from __future__ import annotations

from .core import CLOCK, PRICES, MqlPrinter, number
from .plan import plan

SUMMER = """
// {dst}
datetime Sunday(const int year, const int month, const int rank)
{
   MqlDateTime d;
   ZeroMemory(d);
   d.year = year;
   d.mon = month;
   d.day = 1;
   datetime first = StructToTime(d);
   TimeToStruct(first, d);
   return first + ((7 - d.day_of_week) % 7 + 7 * (rank - 1)) * 86400;
}

bool UsSummer(const datetime utc)
{
   MqlDateTime d;
   TimeToStruct(utc, d);
   return utc >= Sunday(d.year, 3, 2) + 7 * 3600 && utc < Sunday(d.year, 11, 1) + 6 * 3600;
}

bool EuropeSummer(const datetime utc)
{
   MqlDateTime d;
   TimeToStruct(utc, d);
   return utc >= Sunday(d.year, 4, 1) - 7 * 86400 + 3600 && utc < Sunday(d.year, 11, 1) - 7 * 86400 + 3600;
}

datetime ToUtc(const datetime server)
{
   datetime utc = server - BrokerWinterOffset * 3600;
   if (BrokerUsSummerTime && UsSummer(utc - 3600))
   {
      utc = utc - 3600;
   }
   return utc;
}
"""


def clocks(used, pad) -> list[str]:
    out = []
    shift = {"utc": "0", "ny": "(UsSummer(utc) ? -4 : -5)", "london": "(EuropeSummer(utc) ? 1 : 0)", "berlin": "(EuropeSummer(utc) ? 2 : 1)", "tokyo": "9"}
    if any(x in used for x in CLOCK):
        out.append("datetime utc = ToUtc(bar.time);")
    for town, h in shift.items():
        if f"{town}_day" in used or f"{town}_minute" in used:
            out.append(f"long {town}Time = (long)utc + {h} * 3600;")
            if f"{town}_day" in used:
                out.append(f"b_{town}_day[i] = (double)({town}Time / 86400);")
            if f"{town}_minute" in used:
                out.append(f"b_{town}_minute[i] = (double)(({town}Time % 86400) / 60);")
    if "utc_month" in used:
        out += ["MqlDateTime parts;", "TimeToStruct(utc, parts);", "b_utc_month[i] = parts.year * 12.0 + parts.mon - 1.0;"]
    return [pad + x for x in out]


def render(spec, minutes, costs, account, head, fr, title):
    g, res = plan(spec, minutes)
    p, used = MqlPrinter(g), g.used()
    t = (lambda a, b: a) if fr else (lambda a, b: b)
    base = [x for x in PRICES if x in used or x == "close"] + [x for x in CLOCK if x in used]
    series = [f"b_{x}" for x in base] + [o for b in g.blocks for o in b.outs]
    sl, tp = float(spec.get("sl_atr", 0)), float(spec.get("tp_atr", 0))
    period = {1: "M1", 5: "M5", 15: "M15", 30: "M30", 60: "H1", 240: "H4", 1440: "D1"}[minutes]
    timed = any(x in used for x in CLOCK)
    now = {"open": "bar.open", "high": "bar.high", "low": "bar.low", "close": "bar.close", "volume": "(UseRealVolume ? (double)bar.real_volume : (double)bar.tick_volume)"}
    inputs = [("bool", "EnableTrading", "false", t("Sécurité : aucun ordre sur un compte tant que cette case est à false. Le testeur de stratégie n'est pas concerné",
        "Safety: no order on an account while this is false. The strategy tester is not concerned")),
              ("double", "RiskPercent", number(100 * account.risk), t("Risque par trade, en % du solde", "Risk per trade, % of the balance")),
              ("double", "AllocationPercent", number(100 * account.allocation), t("Part du solde quand il n'y a pas de stop, en %", "Share of the balance without a stop, %")),
              ("double", "MaxLeverage", number(account.max_leverage), t("Levier maximal", "Maximum leverage")),
              ("double", "FixedLots", "0.0", t("Lots fixes, 0 pour utiliser le risque", "Fixed lots, 0 to use the risk")),
              ("bool", "AllowShort", str(account.allow_short).lower(), t("Autoriser les ventes", "Allow short trades")),
              ("double", "StopAtr", number(sl), t("Stop en ATR, 0 pour aucun", "Stop in ATR, 0 for none")),
              ("double", "TargetAtr", number(tp), t("Objectif en ATR, 0 pour aucun", "Target in ATR, 0 for none")),
              ("bool", "CheckTimeframe", "true", t("Refuser une autre unité de temps", "Refuse another timeframe")),
              ("int", "HistoryBars", str(max(5000, 5 * g.reach())), t("Barres lues au départ pour préparer les indicateurs", "Bars read at the start to prepare the indicators")),
              ("long", "MagicNumber", "20260101", t("Numéro qui reconnaît les positions de ce robot", "Number that marks the positions of this robot"))]
    if timed:
        inputs += [("int", "BrokerWinterOffset", "2", t("Heure du serveur moins UTC en hiver : à vérifier chez ton courtier", "Server time minus UTC in winter: check with your broker")),
                   ("bool", "BrokerUsSummerTime", "true", t("Le serveur avance d'une heure en été aux dates américaines : à vérifier",
                       "The server moves one hour in summer on the US dates: check it"))]
    if "volume" in used:
        inputs += [("bool", "UseRealVolume", "false", t("true pour le volume réel, false pour le nombre de ticks", "true for the real volume, false for the number of ticks"))]
    text = f'''{chr(10).join("// " + x if x else "//" for x in head)}
#property version "1.00"
#property description "{title}"

#include <Trade\\Trade.mqh>

{chr(10).join(f"input {k} {n} = {v}; // {c}" for k, n, v, c in inputs)}

CTrade trade;
double NOTHING;            // {t("valeur absente", "missing value")}
int total = 0;             // {t("barres fermées déjà lues", "closed bars already read")}
int room = 0;
datetime lastClosed = 0;
datetime lastSeen = 0;
int blocked = 0;           // {t("sens fermé par un stop ou un objectif : il attend un nouveau signal", "side closed by a stop or a target: it waits for a new signal")}
int expected = 0;
bool started = false;
{chr(10).join(f"double {x}[];" for x in series)}

double Ago(const double &x[], const int i, const int k)
{{
   return i >= k ? x[i - k] : NOTHING;
}}

void Grow(double &x[], const int from, const int size)
{{
   ArrayResize(x, size);
   for (int k = from; k < size; k++)
   {{
      x[k] = NOTHING;
   }}
}}
{SUMMER.replace("{dst}", t("Heures : passage du serveur à UTC, puis à l'heure des places. Heure d'été calculée avec les règles américaines (depuis 2007) et européennes",
    "Hours: from the server to UTC, then to the city. Summer time follows the US rules (since 2007) and the European ones")) if timed else ""}
// {t("Tous les calculs d'une barre fermée. Rien ne lit une barre plus récente", "All the calculations of a closed bar. Nothing reads a more recent bar")}
void Compute(const MqlRates &bar)
{{
   int i = total;
   if (i >= room)
   {{
      int size = room + 5000;
{chr(10).join(f"      Grow({x}, room, size);" for x in series)}
      room = size;
   }}
{chr(10).join(f"   b_{x}[i] = {now[x]};" for x in base if x in now)}
{chr(10).join(clocks(used, "   "))}
{chr(10).join(p.blocks(1))}
   total = i + 1;
   lastClosed = bar.time;
}}

bool ReadBars()
{{
   MqlRates bars[];
   int got = 0;
   if (total > 0)
   {{
      got = CopyRates(_Symbol, _Period, 1, 100, bars);
      if (got <= 0)
      {{
         return false;
      }}
      if (bars[0].time > lastClosed) // {t("trop de barres manquées : tout est relu", "too many missed bars: everything is read again")}
      {{
         total = 0;
      }}
   }}
   if (total == 0)
   {{
      lastClosed = 0;
      got = CopyRates(_Symbol, _Period, 1, HistoryBars, bars);
   }}
   if (got <= 0)
   {{
      return false;
   }}
   for (int k = 0; k < got; k++)
   {{
      if (bars[k].time > lastClosed)
      {{
         Compute(bars[k]);
      }}
   }}
   return total > 0;
}}

// {t("Position de ce robot : 1, -1 ou 0", "Position of this robot: 1, -1 or 0")}
int Side(ulong &ticket)
{{
   for (int k = PositionsTotal() - 1; k >= 0; k--)
   {{
      ulong id = PositionGetTicket(k);
      if (id > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == MagicNumber)
      {{
         ticket = id;
         return PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1;
      }}
   }}
   return 0;
}}

double Lots(const double price, const double distance)
{{
   double tick = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double worth = tick > 0.0 ? SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE) / tick : 0.0; // {t("argent par point de prix et par lot", "money per price unit and per lot")}
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double money = AccountInfoDouble(ACCOUNT_BALANCE);
   if (worth <= 0.0 || step <= 0.0 || money <= 0.0)
   {{
      return 0.0;
   }}
   double lots = StopAtr > 0.0 ? money * RiskPercent / 100.0 / (distance * worth) : money * AllocationPercent / 100.0 / (price * worth);
   if (FixedLots > 0.0)
   {{
      lots = FixedLots;
   }}
   lots = MathMin(lots, money * MaxLeverage / (price * worth));
   lots = MathMin(MathFloor(lots / step + 0.0000001) * step, SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX));
   return lots >= SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN) ? NormalizeDouble(lots, 8) : 0.0;
}}

double OnTick(const double price)
{{
   double tick = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   return NormalizeDouble(MathRound(price / tick) * tick, (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS));
}}

bool Done()
{{
   uint code = trade.ResultRetcode();
   return code == TRADE_RETCODE_DONE || code == TRADE_RETCODE_DONE_PARTIAL || code == TRADE_RETCODE_PLACED;
}}

void Decide()
{{
   int i = total - 1;
   double signal = {res["target"]}[i];
   double range = {res["atr"] + "[i]" if res["atr"] else "0.0"};
   ulong ticket = 0;
   int side = Side(ticket);
   int want = signal > 0.0 ? 1 : (signal < 0.0 ? -1 : 0);
   bool fresh = MathAbs(signal) == 2.0;
   if (want < 0 && !AllowShort)
   {{
      want = 0;
   }}
   if (!started) // {t("au démarrage, un signal déjà ancien n'est pas rejoint", "at the start, a signal that is already old is not joined")}
   {{
      started = true;
      if (side == 0)
      {{
         blocked = want;
      }}
   }}
   else if (expected != 0 && side == 0)
   {{
      blocked = expected;
   }}
   if (want != blocked || fresh)
   {{
      blocked = 0;
   }}
   expected = side;
   if (side != 0 && want != side)
   {{
      if (!trade.PositionClose(ticket) || !Done())
      {{
         Print("{t("Fermeture refusée : ", "Close refused: ")}", trade.ResultRetcodeDescription());
         return;
      }}
      side = 0;
      expected = 0;
   }}
   bool ready = StopAtr <= 0.0 || (MathIsValidNumber(range) && range > 0.0);
   if (want == 0 || want == side || blocked != 0 || !ready)
   {{
      return;
   }}
   double price = SymbolInfoDouble(_Symbol, want > 0 ? SYMBOL_ASK : SYMBOL_BID);
   double lots = Lots(price, range * StopAtr);
   if (lots <= 0.0)
   {{
      Print("{t("Aucun ordre : la taille calculée est plus petite que le minimum du courtier.", "No order: the computed size is below the minimum of the broker.")}");
      return;
   }}
   double stop = StopAtr > 0.0 ? OnTick(price - want * range * StopAtr) : 0.0;
   double goal = TargetAtr > 0.0 && MathIsValidNumber(range) ? OnTick(price + want * range * TargetAtr) : 0.0;
   bool sent = want > 0 ? trade.Buy(lots, _Symbol, 0.0, stop, goal) : trade.Sell(lots, _Symbol, 0.0, stop, goal);
   if (!sent || !Done())
   {{
      Print("{t("Ordre refusé : ", "Order refused: ")}", trade.ResultRetcodeDescription());
      return;
   }}
   expected = want;
}}

int OnInit()
{{
   NOTHING = MathArcsin(2.0); // {t("la façon documentée d'obtenir une valeur invalide", "the documented way to get an invalid value")}
   if (CheckTimeframe && _Period != PERIOD_{period})
   {{
      Print("{t(f"Cette stratégie a été testée en {period}. Change l'unité de temps du graphique.", f"This strategy was tested on {period}. Change the timeframe of the chart.")}");
      return INIT_PARAMETERS_INCORRECT;
   }}
   trade.SetExpertMagicNumber((ulong)MagicNumber);
   trade.SetTypeFillingBySymbol(_Symbol);
   if (!EnableTrading && !MQLInfoInteger(MQL_TESTER))
   {{
      Print("{t("EnableTrading est à false : aucun ordre ne sera envoyé.", "EnableTrading is false: no order will be sent.")}");
   }}
   return INIT_SUCCEEDED;
}}

void OnTick()
{{
   datetime opening = iTime(_Symbol, _Period, 0);
   if (opening == lastSeen || opening == 0 || !ReadBars())
   {{
      return;
   }}
   lastSeen = opening;
   if (EnableTrading || MQLInfoInteger(MQL_TESTER))
   {{
      Decide(); // {t("premier prix de la nouvelle barre", "first price of the new bar")}
   }}
}}
'''
    return text.replace("OnTick(price", "ToTick(price").replace("double OnTick(const", "double ToTick(const"), []
