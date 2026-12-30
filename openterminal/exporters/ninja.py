"""NinjaScript 8 strategy (C#)."""
from __future__ import annotations

from .core import CLOCK, PRICES, SharpPrinter, number
from .plan import plan

TOWNS = {"ny": "Eastern Standard Time", "london": "GMT Standard Time", "berlin": "W. Europe Standard Time", "tokyo": "Tokyo Standard Time"}


def clocks(used, minutes, pad):
    if not any(x in used for x in CLOCK):
        return []
    out = ["DateTime utc = DateTime.SpecifyKind(Time[0].Date, DateTimeKind.Utc);"] if minutes >= 1440 else [
        "DateTime utc = TimeZoneInfo.ConvertTimeToUtc(DateTime.SpecifyKind(Time[0], DateTimeKind.Unspecified), NinjaTrader.Core.Globals.GeneralOptions.TimeZoneInfo).AddMinutes(-BarMinutes);"]
    for town in ("utc", *TOWNS):
        if f"{town}_day" in used or f"{town}_minute" in used:
            x = "utc" if town == "utc" else f"{town}Time"
            if town != "utc":
                out.append(f'DateTime {x} = TimeZoneInfo.ConvertTimeFromUtc(utc, TimeZoneInfo.FindSystemTimeZoneById("{TOWNS[town]}"));')
            if f"{town}_day" in used:
                out.append(f"b_{town}_day[i] = Math.Floor(({x} - new DateTime(1970, 1, 1)).TotalDays);")
            if f"{town}_minute" in used:
                out.append(f"b_{town}_minute[i] = {x}.Hour * 60.0 + {x}.Minute;")
    if "utc_month" in used:
        out.append("b_utc_month[i] = utc.Year * 12.0 + utc.Month - 1.0;")
    return [pad + x for x in out]


def render(spec, minutes, costs, account, head, fr, title):
    g, res = plan(spec, minutes)
    p, used = SharpPrinter(g), g.used()
    t = (lambda a, b: a) if fr else (lambda a, b: b)
    base = [x for x in PRICES if x in used or x == "close"] + [x for x in CLOCK if x in used]
    series = [f"b_{x}" for x in base] + [o for b in g.blocks for o in b.outs]
    sl, tp = float(spec.get("sl_atr", 0)), float(spec.get("tp_atr", 0))
    now = {"open": "Open[0]", "high": "High[0]", "low": "Low[0]", "close": "Close[0]", "volume": "Volume[0]"}
    kind, value = ("Day", 1) if minutes >= 1440 else ("Minute", minutes)
    settings = [("bool", "EnableTrading", "false", t("Autoriser les ordres en temps réel", "Allow real-time orders")),
                ("double", "RiskPercent", number(100 * account.risk), t("Risque par trade, en % du capital", "Risk per trade, % of equity")),
                ("double", "AllocationPercent", number(100 * account.allocation), t("Part du capital sans stop, en %", "Share of equity without a stop, %")),
                ("double", "MaxLeverage", number(account.max_leverage), t("Levier maximal", "Maximum leverage")),
                ("double", "StartingCapital", number(account.cash), t("Capital de départ", "Starting capital")),
                ("int", "FixedQuantity", "0", t("Quantité fixe, 0 pour utiliser le risque", "Fixed quantity, 0 to use the risk")),
                ("bool", "AllowShort", str(account.allow_short).lower(), t("Autoriser les ventes", "Allow short trades")),
                ("double", "StopAtr", number(sl), t("Stop en ATR, 0 pour aucun", "Stop in ATR, 0 for none")),
                ("double", "TargetAtr", number(tp), t("Objectif en ATR, 0 pour aucun", "Target in ATR, 0 for none")),
                ("bool", "CheckTimeframe", "true", t("Refuser une autre unité de temps", "Refuse another timeframe"))]
    text = f'''{chr(10).join("// " + x if x else "//" for x in head)}
#region Using declarations
using System;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{{
    public class ExportedStrategy : Strategy
    {{
        private const int BarMinutes = {minutes};
        private int room;
        private int blocked;   // {t("sens fermé par un stop ou un objectif : il attend un nouveau signal", "side closed by a stop or a target: it waits for a new signal")}
        private int expected;
        private bool wrongPeriod;
{chr(10).join(f"        private double[] {x};" for x in series)}

        protected override void OnStateChange()
        {{
            if (State == State.SetDefaults)
            {{
                Name = "ExportedStrategy";
                Description = "{title}";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                BarsRequiredToTrade = 0;
                // {t("Sécurité : aucun ordre en temps réel tant que EnableTrading est à false. Le test historique n'est pas concerné",
                    "Safety: no real-time order while EnableTrading is false. The historical test is not concerned")}
{chr(10).join(f"                {n} = {v};" for _, n, v, _ in settings)}
            }}
            else if (State == State.DataLoaded)
            {{
                room = 0;
                blocked = 0;
                expected = 0;
{chr(10).join(f"                {x} = new double[0];" for x in series)}
                wrongPeriod = CheckTimeframe && (BarsPeriod.BarsPeriodType != BarsPeriodType.{kind} || BarsPeriod.Value != {value});
                if (wrongPeriod)
                {{
                    Print("{t(f"Cette stratégie a été testée en {minutes} minutes. Change l'unité de temps.", f"This strategy was tested on {minutes} minute bars. Change the timeframe.")}");
                }}
            }}
        }}

        private double Ago(double[] x, int i, int k)
        {{
            return i >= k ? x[i - k] : double.NaN;
        }}

        private double[] Grow(double[] x, int size)
        {{
            double[] y = new double[size];
            for (int k = 0; k < size; k++)
            {{
                y[k] = k < x.Length ? x[k] : double.NaN;
            }}
            return y;
        }}

        // {t("Tous les calculs d'une barre fermée. Rien ne lit une barre plus récente", "All the calculations of a closed bar. Nothing reads a more recent bar")}
        private void Compute(int i)
        {{
            if (i >= room)
            {{
                room = Math.Max(5000, 2 * room);
{chr(10).join(f"                {x} = Grow({x}, room);" for x in series)}
            }}
{chr(10).join(f"            b_{x}[i] = {now[x]};" for x in base if x in now)}
{chr(10).join(clocks(used, minutes, " " * 12))}
{chr(10).join(p.blocks(3))}
        }}

        protected override void OnBarUpdate()
        {{
            if (BarsInProgress != 0 || wrongPeriod)
            {{
                return;
            }}
            int i = CurrentBar;
            Compute(i);
            if (State == State.Realtime && !EnableTrading)
            {{
                return;
            }}
            double signal = {res["target"]}[i];
            double range = {res["atr"] + "[i]" if res["atr"] else "0.0"};
            int side = Position.MarketPosition == MarketPosition.Long ? 1 : Position.MarketPosition == MarketPosition.Short ? -1 : 0;
            int want = signal > 0.0 ? 1 : signal < 0.0 ? -1 : 0;
            if (want < 0 && !AllowShort)
            {{
                want = 0;
            }}
            if (expected != 0 && side == 0)
            {{
                blocked = expected;
            }}
            if (want != blocked || Math.Abs(signal) == 2.0)
            {{
                blocked = 0;
            }}
            expected = side;
            int quantity = 0;
            if (want != 0 && want != side && blocked == 0 && (StopAtr <= 0.0 || (!double.IsNaN(range) && range > 0.0)))
            {{
                quantity = Quantity(range * StopAtr);
                if (quantity < 1)
                {{
                    Print("{t("Aucun ordre : le risque demandé est plus petit qu'un contrat.", "No order: the risk asked is smaller than one contract.")}");
                }}
            }}
            if (quantity >= 1)
            {{
                string name = want > 0 ? "Long" : "Short";
                if (StopAtr > 0.0)
                {{
                    SetStopLoss(name, CalculationMode.Ticks, Math.Max(1.0, Math.Round(range * StopAtr / TickSize)), false);
                }}
                if (TargetAtr > 0.0)
                {{
                    SetProfitTarget(name, CalculationMode.Ticks, Math.Max(1.0, Math.Round(range * TargetAtr / TickSize)));
                }}
                if (want > 0)
                {{
                    EnterLong(quantity, name); // {t("retourne aussi une vente ouverte", "also reverses an open short")}
                }}
                else
                {{
                    EnterShort(quantity, name);
                }}
                expected = want;
            }}
            else if (side != 0 && want != side)
            {{
                if (side > 0)
                {{
                    ExitLong("Signal", "Long");
                }}
                else
                {{
                    ExitShort("Signal", "Short");
                }}
                expected = 0;
            }}
        }}

        private int Quantity(double distance)
        {{
            if (FixedQuantity > 0)
            {{
                return FixedQuantity;
            }}
            double point = Instrument.MasterInstrument.PointValue;
            double money = StartingCapital + SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit + Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
            if (money <= 0.0)
            {{
                return 0;
            }}
            double size = StopAtr > 0.0 ? money * RiskPercent / 100.0 / (distance * point) : money * AllocationPercent / 100.0 / (Close[0] * point);
            return (int)Math.Floor(Math.Min(size, money * MaxLeverage / (Close[0] * point)));
        }}

        #region Properties
{chr(10).join(f"""        [NinjaScriptProperty]
        [Display(Name = "{n}", Description = "{c}", Order = {k}, GroupName = "{t("Réglages", "Settings")}")]
        public {kind_} {n}
        {{ get; set; }}
""" for k, (kind_, n, _, c) in enumerate(settings, 1))}        #endregion
    }}
}}
'''
    return text, []
