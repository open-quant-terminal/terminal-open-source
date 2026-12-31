"""Machines that run the exported code without the platforms: a small Pine Script interpreter, and stand-ins of the MQL5 and NinjaScript functions for a C++ compiler.

They know nothing of the exporter: they read its text. The broker fills like the engine of the terminal (next open, stop before target), so that only the exported logic is judged.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

NAN = float("nan")


class Broker:
    """One position, market orders at the next open, stop and target at a distance from the entry."""

    def __init__(self, rows, tick=1e-8, cash=10_000.0):
        self.rows, self.tick, self.cash = rows, tick, cash
        self.pos, self.size, self.entry, self.at, self.stop, self.goal = 0, 0.0, 0.0, 0, None, None
        self.orders, self.exits, self.trades, self.i = [], {}, [], 0

    def close(self, px, why):
        self.trades.append((self.at, self.i, self.pos, self.entry, px, why))
        self.cash += (px - self.entry) * self.pos * self.size
        self.pos, self.size = 0, 0.0

    def bar(self, i):
        self.i = i
        o, h, low, c = self.rows[i][:4]
        for kind, side, name, qty in self.orders:
            if self.pos and (kind == "close" or side != self.pos):
                self.close(o, "signal")
            if kind == "entry" and not self.pos:
                self.pos, self.size, self.entry, self.at = side, qty, o, i
                loss, gain = self.exits.get(name, (NAN, NAN))
                self.stop = o - side * loss * self.tick if loss == loss else None
                self.goal = o + side * gain * self.tick if gain == gain else None
        self.orders, self.exits = [], {}
        if self.pos:
            s, hit = self.pos, None
            if self.stop is not None and (low <= self.stop if s > 0 else h >= self.stop):
                hit = (min(self.stop, o) if s > 0 else max(self.stop, o), "stop")
            elif self.goal is not None and (h >= self.goal if s > 0 else low <= self.goal):
                hit = (self.goal, "target")
            elif i == len(self.rows) - 1:
                hit = (c, "end")
            if hit:
                self.close(*hit)

    def equity(self, c):
        return self.cash + (c - self.entry) * self.pos * self.size


# ---------------------------------------------------------------- Pine Script

TOKEN = re.compile(r'\s*(?:(\d+\.\d+|\d+)|("[^"]*")|([A-Za-z_][\w.]*)|(:=|==|!=|<=|>=|[-+*/%<>=?:(),\[\]]))')


class Pine:
    """Enough Pine to run what the exporter writes. Anything else stops it."""

    def __init__(self, text):
        self.globals_: list[str] = []
        self.persist: list[str] = []
        self.lines = [x for x in (re.sub(r"\s*//.*$", "", y) if '"' not in y else re.sub(r'\s*//[^"]*$', "", y) for y in text.splitlines()) if x.strip()]
        self.code = self.translate()

    def tokens(self, s):
        out, at = [], 0
        s = s.rstrip()
        while at < len(s):
            m = TOKEN.match(s, at)
            assert m, f"unknown Pine text: {s[at:]!r}"
            out.append(next((k, v) for k, v in zip(("n", "s", "w", "o"), m.groups(), strict=True) if v))
            at = m.end()
        return [*out, ("end", "")]

    def expr(self, s):
        self.t = self.tokens(s)
        out = self.ternary()
        assert self.t[0][0] == "end", (s, self.t[:3])
        return out

    def take(self, v=None):
        k, x = self.t.pop(0)
        assert v is None or x == v, (v, x)
        return x

    def ternary(self):
        c = self.binary(0)
        if self.t[0][1] == "?":
            self.take()
            a = self.ternary()
            self.take(":")
            return f"({a} if {c} else {self.ternary()})"
        return c

    LEVELS = (("or",), ("and",), ("==", "!="), (">", "<", ">=", "<="), ("+", "-"), ("*", "/", "%"))

    def binary(self, k):
        if k == len(self.LEVELS):
            return self.unary()
        a = self.binary(k + 1)
        while self.t[0][1] in self.LEVELS[k]:
            op, b = self.take(), self.binary(k + 1)
            # Pine rounds both sides of a comparison to nine decimals (type system page of its manual)
            a = f"(nine({a}) {op} nine({b}))" if k in (2, 3) else f"({a} {op} {b})"
        return a

    def unary(self):
        if self.t[0][1] in ("not", "-"):
            return f"({self.take()} {self.unary()})"
        kind, x = self.t.pop(0)
        if x == "(":
            a = self.ternary()
            self.take(")")
            return f"({a})"
        if kind in ("n", "s"):
            return x
        assert kind == "w", x
        if self.t[0][1] == "(":
            self.take()
            args = []
            while self.t[0][1] != ")":
                if self.t[0][0] == "w" and self.t[1][1] == "=":
                    name = self.take()
                    self.take("=")
                    args.append(f"{name}={self.ternary()}")
                else:
                    args.append(self.ternary())
                if self.t[0][1] == ",":
                    self.take()
            self.take(")")
            return f"{x.replace('.', '_')}({', '.join(args)})"
        if self.t[0][1] == "[":
            self.take()
            k = self.ternary()
            self.take("]")
            return f"ago({x}, H_{x}, i, {k})"
        return {"na": "nan", "true": "True", "false": "False"}.get(x, x.replace(".", "_"))

    def translate(self):
        out = []
        for line in self.lines:
            pad = re.match(r" *", line)[0]
            s = line.strip()
            if m := re.fullmatch(r"(var )?(float|int|bool) (\w+) = (.+)", s):
                if not pad:
                    self.globals_.append(m[3])
                if m[1]:
                    self.persist.append(m[3])
                    out.append(f"{pad}{m[3]} = {self.expr(m[4])} if i == 0 else P['{m[3]}']")
                else:
                    out.append(f"{pad}{m[3]} = {self.expr(m[4])}")
            elif m := re.fullmatch(r"(\w+) := (.+)", s):
                out.append(f"{pad}{m[1]} = {self.expr(m[2])}")
            elif m := re.fullmatch(r"for (\w+) = (\d+) to (\d+)", s):
                assert int(m[2]) <= int(m[3])  # Pine would count backwards
                out.append(f"{pad}for {m[1]} in range({m[2]}, {int(m[3]) + 1}):")
            elif m := re.fullmatch(r"(if|else if) (.+)", s):
                out.append(f"{pad}{'if' if m[1] == 'if' else 'elif'} {self.expr(m[2])}:")
            elif s == "else":
                out.append(f"{pad}else:")
            else:
                out.append(pad + self.expr(s))
        return out

    def run(self, df, minutes, tick=1e-8):
        rows = list(df[["open", "high", "low", "close", "volume"]].itertuples(index=False, name=None))
        stamps = [t.to_pydatetime() for t in df["timestamp"]]
        b = Broker(rows, tick)
        towns: dict = {}

        def local(ms, zone):
            if (ms, zone) not in towns:
                towns[ms, zone] = datetime.fromtimestamp(ms / 1000, UTC).astimezone(ZoneInfo(zone))
            return towns[ms, zone]

        def stamp(zone, y, mo, d, h, m):
            return int(datetime(y, mo, d, h, m, tzinfo=ZoneInfo(zone)).timestamp() * 1000)

        def ago(now, past, i, k):
            assert k <= self.reach, "beyond max_bars_back"
            return now if k == 0 else past[i - k] if i >= k else NAN

        def entry(name, side, qty):
            b.orders.append(("entry", side, name, qty))

        def close(name, comment):
            b.orders.append(("close", 0, name, 0))

        def leave(name, from_entry, loss, profit, comment_loss, comment_profit):
            b.exits[from_entry] = (loss, profit)

        def declare(title, **k):
            self.reach = k["max_bars_back"]
            assert k["process_orders_on_close"] is False and k["pyramiding"] == 0
            return None

        prices = ("open", "high", "low", "close", "volume")
        space = {"nan": NAN, "nine": lambda x: round(x, 9), "ago": ago, "na": lambda x: x != x, "strategy": declare, "strategy_entry": entry, "strategy_close": close, "strategy_exit": leave,
                 "strategy_long": 1, "strategy_short": -1, "strategy_commission_percent": 0, "syminfo_mintick": tick, "syminfo_pointvalue": 1.0,
                 "input_float": lambda v, *a, **k: v, "input_bool": lambda v, *a, **k: v, "timeframe_in_seconds": lambda: minutes * 60, "timestamp": stamp,
                 "hour": lambda t, z: local(t, z).hour, "minute": lambda t, z: local(t, z).minute, "year": lambda t, z: local(t, z).year, "month": lambda t, z: local(t, z).month,
                 "dayofmonth": lambda t, z: local(t, z).day, "math_pow": pow, "P": {},
                 **{f"math_{k}": getattr(math, k) for k in ("sqrt", "log", "exp", "atan", "floor")}, "math_max": max, "math_min": min, "math_abs": abs}
        names = [*prices, *self.globals_]
        head = [f"    H_{x} = H['{x}']" for x in names]
        body = ["def step(i, H, time, open, high, low, close, volume, barstate_isfirst, strategy_position_size, strategy_equity):", *head, *("    " + x for x in self.code),
                *(f"    H_{x}.append({x})" for x in names), *(f"    P['{x}'] = {x}" for x in self.persist)]
        exec("\n".join(body), space)
        past = {x: [] for x in names}
        for i, r in enumerate(rows):
            b.bar(i)
            space["step"](i, past, int(stamps[i].timestamp() * 1000), *r, i == 0, b.pos * b.size, b.equity(r[3]))
        return b.trades


# ---------------------------------------------------------------- C++

COMMON = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>
#include <algorithm>
template <class T> struct Arr {
  std::vector<T> v; int Length = 0;
  Arr() {} explicit Arr(int n) : v(n), Length(n) {}
  T &operator[](int i) { if (i < 0 || i >= (int)v.size()) { fprintf(stderr, "out of range %d / %zu\n", i, v.size()); abort(); } return v[i]; }
  const T &operator[](int i) const { return const_cast<Arr *>(this)->operator[](i); }
};
struct Row { long long t; double o, h, l, c, v; };
std::vector<Row> rows; int cur = 0;
int pos = 0, at = 0; double size_ = 0, entry_ = 0, sl_ = 0, tp_ = 0, cash_ = 10000;
void closeAt(double px, const char *why) { printf("%d,%d,%d,%.17g,%.17g,%s\n", at, cur, pos, entry_, px, why); cash_ += (px - entry_) * pos * size_; pos = 0; size_ = 0; }
void openAt(int side, double q, double px, double sl, double tp) { pos = side; size_ = q; entry_ = px; sl_ = sl; tp_ = tp; at = cur; }
void inside() {
  if (!pos) return; Row &r = rows[cur];
  if (sl_ > 0 && (pos > 0 ? r.l <= sl_ : r.h >= sl_)) closeAt(pos > 0 ? std::min(sl_, r.o) : std::max(sl_, r.o), "stop");
  else if (tp_ > 0 && (pos > 0 ? r.h >= tp_ : r.l <= tp_)) closeAt(tp_, "target");
  else if (cur == (int)rows.size() - 1) closeAt(r.c, "end");
}
void load(const char *path) { FILE *f = fopen(path, "r"); Row r; while (fscanf(f, "%lld,%lf,%lf,%lf,%lf,%lf", &r.t, &r.o, &r.h, &r.l, &r.c, &r.v) == 6) rows.push_back(r); fclose(f); }
"""

MQL = COMMON + r"""
typedef long long datetime; typedef unsigned long long mql_ulong; typedef unsigned int mql_uint;
#define ulong mql_ulong  // Linux already has these names, with another size
#define uint mql_uint
struct MqlRates { datetime time; double open, high, low, close; long long tick_volume, real_volume; };
struct MqlDateTime { int year, mon, day, hour, min, sec, day_of_week, day_of_year; };
void ZeroMemory(MqlDateTime &d) { d = MqlDateTime(); }
datetime StructToTime(MqlDateTime &d) { tm t = {}; t.tm_year = d.year - 1900; t.tm_mon = d.mon - 1; t.tm_mday = d.day; t.tm_hour = d.hour; t.tm_min = d.min; t.tm_sec = d.sec; return timegm(&t); }
bool TimeToStruct(datetime x, MqlDateTime &d) { time_t s = x; tm t; gmtime_r(&s, &t); d = {t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec, t.tm_wday, t.tm_yday};
    return true; }
bool MathIsValidNumber(double x) { return std::isfinite(x); }
double MathAbs(double x) { return fabs(x); } double MathMax(double a, double b) { return std::max(a, b); } double MathMin(double a, double b) { return std::min(a, b); }
double MathSqrt(double x) { return sqrt(x); } double MathLog(double x) { return log(x); } double MathExp(double x) { return exp(x); } double MathArctan(double x) { return atan(x); }
double MathArcsin(double x) { return asin(x); } double MathFloor(double x) { return floor(x); } double MathRound(double x) { return round(x); } double MathPow(double a, double b) { return pow(a, b); }
double NormalizeDouble(double x, int d) { double k = pow(10, d); return round(x * k) / k; }
template <class T> int ArrayResize(Arr<T> &a, int n) { a.v.resize(n); return n; }
template <class... A> void Print(A...) {}
enum { PERIOD_M1 = 1, PERIOD_M5 = 5, PERIOD_M15 = 15, PERIOD_M30 = 30, PERIOD_H1 = 16385, PERIOD_H4 = 16388, PERIOD_D1 = 16408 };
enum { INIT_SUCCEEDED, INIT_FAILED, INIT_PARAMETERS_INCORRECT = 32767, MQL_TESTER = 6, POSITION_SYMBOL = 0, POSITION_MAGIC = 12, POSITION_TYPE = 2, POSITION_TYPE_BUY = 0, POSITION_TYPE_SELL = 1 };
enum { SYMBOL_ASK, SYMBOL_BID, SYMBOL_TRADE_TICK_SIZE, SYMBOL_TRADE_TICK_VALUE, SYMBOL_VOLUME_STEP, SYMBOL_VOLUME_MIN, SYMBOL_VOLUME_MAX, SYMBOL_DIGITS, ACCOUNT_BALANCE };
enum { TRADE_RETCODE_PLACED = 10008, TRADE_RETCODE_DONE = 10009, TRADE_RETCODE_DONE_PARTIAL = 10010 };
const std::string _Symbol = "TEST"; int _Period = PERIOD_; bool tester = true; int sent = 0;
long long serverShift(long long utc);
int MQLInfoInteger(int) { return tester; }
datetime iTime(const std::string &, int, int k) { return serverShift(rows[cur - k].t); }
int CopyRates(const std::string &, int, int start, int count, Arr<MqlRates> &out) {
  int last = cur - start, n = std::min(count, last + 1); out.v.clear();
  for (int k = last - n + 1; k <= last; k++) out.v.push_back({serverShift(rows[k].t), rows[k].o, rows[k].h, rows[k].l, rows[k].c, (long long)rows[k].v, 0});
  return n; }
double SymbolInfoDouble(const std::string &, int k) { return k <= SYMBOL_BID ? rows[cur].o : k == SYMBOL_VOLUME_MAX ? 1e12 : 1e-8; }
long long SymbolInfoInteger(const std::string &, int) { return 8; }
double AccountInfoDouble(int) { return cash_; }
int PositionsTotal() { return pos != 0; } ulong PositionGetTicket(int) { return 7; } std::string PositionGetString(int) { return _Symbol; }
long long PositionGetInteger(int k); ulong magic_ = 0; long long PositionGetInteger(int k) { return k == POSITION_MAGIC ? magic_ : pos > 0 ? POSITION_TYPE_BUY : POSITION_TYPE_SELL; }
struct CTrade {
  void SetExpertMagicNumber(ulong m) { magic_ = m; } bool SetTypeFillingBySymbol(const std::string &) { return true; }
  uint ResultRetcode() { return TRADE_RETCODE_DONE; } std::string ResultRetcodeDescription() { return ""; }
  bool PositionClose(ulong) { closeAt(rows[cur].o, "signal"); return true; }
  bool Buy(double q, const std::string &, double, double sl, double tp) { sent++; openAt(1, q, rows[cur].o, sl, tp); return true; }
  bool Sell(double q, const std::string &, double, double sl, double tp) { sent++; openAt(-1, q, rows[cur].o, sl, tp); return true; }
};
"""

MQL_MAIN = r"""
// A server on New York time plus 7 hours: the usual one
long long serverShift(long long utc) { setenv("TZ", "America/New_York", 1); tzset(); time_t s = utc; tm t; localtime_r(&s, &t); return utc + t.tm_gmtoff + 7 * 3600; }
int main(int n, char **a) { load(a[1]); tester = n < 3; if (OnInit() != INIT_SUCCEEDED) return 3;
  for (cur = 1; cur < (int)rows.size(); cur++) { OnTick(); OnTick(); inside(); } fprintf(stderr, "sent %d\n", sent); }
"""

NINJA = COMMON + r"""
typedef std::string string;
const double NaN_ = std::nan("");
struct Enum { int v = 0; void operator=(int x) { v = x; } bool operator==(int x) const { return v == x; } bool operator!=(int x) const { return v != x; } };
struct MathT { double Abs(double x) { return fabs(x); } double Max(double a, double b) { return std::max(a, b); } int Max(int a, int b) { return std::max(a, b);
    } double Min(double a, double b) { return std::min(a, b); }
  double Sqrt(double x) { return sqrt(x); } double Log(double x) { return log(x); } double Exp(double x) { return exp(x); } double Atan(double x) { return atan(x);
      } double Floor(double x) { return floor(x); }
  double Pow(double a, double b) { return pow(a, b); } double Round(double x) { return nearbyint(x); } } Math;
struct StateT : Enum { using Enum::operator=; enum { SetDefaults, Configure, DataLoaded, Historical, Realtime }; } State;
struct CalcT : Enum { using Enum::operator=; enum { OnBarClose }; } Calculate; struct HandlingT : Enum { using Enum::operator=; enum { AllEntries }; } EntryHandling;
struct SideT : Enum { using Enum::operator=; enum { Flat, Long, Short }; } MarketPosition; struct ModeT { enum { Ticks }; } CalculationMode; struct UnitT { enum { Currency }; } PerformanceUnit;
struct TypeT : Enum { using Enum::operator=; enum { Minute, Day }; } BarsPeriodType;
struct { TypeT BarsPeriodType; int Value; } BarsPeriod;
struct { SideT MarketPosition; double GetUnrealizedProfitLoss(int, double c) { return (c - entry_) * pos * size_ * 1e-6; } } Position;
struct { struct { double PointValue = 1e-6; } MasterInstrument; } Instrument;
struct { struct { struct { struct { double CumProfit = 0; } Currency; } TradesPerformance; } AllTrades; } SystemPerformance;
double TickSize = 1e-8; int CurrentBar = 0, BarsInProgress = 0, EntriesPerDirection, BarsRequiredToTrade; bool IsExitOnSessionCloseStrategy; string Name, Description;
struct Zone { string id; };
struct Span { double TotalDays; };
struct DateTime { long long s = 0; int Hour = 0, Minute = 0, Year = 0, Month = 0;
  DateTime() {} explicit DateTime(long long x) : s(x) { time_t q = x; tm t; gmtime_r(&q, &t); Hour = t.tm_hour; Minute = t.tm_min; Year = t.tm_year + 1900; Month = t.tm_mon + 1; }
  DateTime(int y, int m, int d) { tm t = {}; t.tm_year = y - 1900; t.tm_mon = m - 1; t.tm_mday = d; *this = DateTime((long long)timegm(&t)); }
  DateTime AddMinutes(int m) const { return DateTime(s + 60LL * m); } Span operator-(const DateTime &o) const { return {(s - o.s) / 86400.0};
      } DateTime Day() const { return DateTime(s - ((s % 86400) + 86400) % 86400); } };
struct { enum { Utc, Unspecified }; } DateTimeKind; DateTime SpecifyKind(DateTime d, int) { return d; }
struct { Zone FindSystemTimeZoneById(const char *x) { return {x}; }
  // The platform is set on Tokyo time
  DateTime ConvertTimeToUtc(DateTime d, Zone z) { if (z.id != "platform") abort(); return DateTime(d.s - 9 * 3600); }
  DateTime ConvertTimeFromUtc(DateTime d, Zone z) { const char *n = z.id == "Eastern Standard Time" ? "America/New_York" : z.id == "GMT Standard Time" ? "Europe/London"
    : z.id == "W. Europe Standard Time" ? "Europe/Berlin" : z.id == "Tokyo Standard Time" ? "Asia/Tokyo" : "";
    if (!*n) abort(); setenv("TZ", n, 1); tzset(); time_t s = d.s; tm t; localtime_r(&s, &t); return DateTime(d.s + t.tm_gmtoff); } } TimeZoneInfo;
struct { struct { struct { struct { Zone TimeZoneInfo = {"platform"}; } GeneralOptions; } Globals; } Core; } NinjaTrader;
template <class F> struct Look { F f; auto operator[](int k) { if (k) abort(); return f(); } }; template <class F> Look(F) -> Look<F>;
int STEP_MIN = 0;
auto Open = Look{[] { return rows[cur].o; }}; auto High = Look{[] { return rows[cur].h; }}; auto Low = Look{[] { return rows[cur].l; }}; auto Close = Look{[] { return rows[cur].c; }};
    auto Volume = Look{[] { return rows[cur].v; }};
auto Time = Look{[] { return DateTime(rows[cur].t + (STEP_MIN >= 1440 ? 0 : 60LL * STEP_MIN + 9 * 3600)); }};
struct Order { string kind; int side; double q; }; std::vector<Order> orders; double lossT[3], gainT[3]; int asked = 0;
template <class T> void Print(T) {}
struct Strategy {
  void SetStopLoss(string n, int, double t, bool) { lossT[n == "Long" ? 1 : 2] = t; } void SetProfitTarget(string n, int, double t) { gainT[n == "Long" ? 1 : 2] = t; }
  void EnterLong(int q, string) { asked++; orders.push_back({"entry", 1, (double)q}); } void EnterShort(int q, string) { asked++; orders.push_back({"entry", -1, (double)q}); }
  void ExitLong(string, string) { orders.push_back({"close", 0, 0}); } void ExitShort(string, string) { orders.push_back({"close", 0, 0}); } };
"""

NINJA_MAIN = r"""
int main(int n, char **a) { load(a[1]); ExportedStrategy s; STEP_MIN = s.BarMinutes; BarsPeriod.BarsPeriodType = STEP_MIN >= 1440 ? BarsPeriodType.Day : BarsPeriodType.Minute;
    BarsPeriod.Value = STEP_MIN >= 1440 ? 1 : STEP_MIN;
  State = State.SetDefaults; s.OnStateChange(); State = State.DataLoaded; s.OnStateChange(); if (n < 3) State = State.Historical; else State = State.Realtime;
  for (cur = 0; cur < (int)rows.size(); cur++) {
    for (auto &o : orders) { double px = rows[cur].o; if (pos && (o.kind == "close" || o.side != pos)) closeAt(px, "signal");
      if (o.kind == "entry" && !pos) { int k = o.side > 0 ? 1 : 2; openAt(o.side, o.q, px, lossT[k] ? px - o.side * lossT[k] * TickSize : 0, gainT[k] ? px + o.side * gainT[k] * TickSize : 0); } }
    orders.clear(); inside(); SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit = (cash_ - 10000) * 1e-6;
    if (pos > 0) Position.MarketPosition = MarketPosition.Long; else if (pos < 0) Position.MarketPosition = MarketPosition.Short; else Position.MarketPosition = MarketPosition.Flat;
    CurrentBar = cur; s.OnBarUpdate(); }
  fprintf(stderr, "sent %d\n", asked); }
"""


def mql_to_cpp(text: str, minutes: int) -> str:
    text = re.sub(r"^#(property|include).*$", "", text, flags=re.M)
    text = re.sub(r"^input ", "static ", text, flags=re.M)
    text = re.sub(r"\b(double|MqlRates) (\w+)\[\];", r"Arr<\1> \2;", text)
    text = re.sub(r"\b(const )?double &(\w+)\[\]", r"\1Arr<double> &\2", text)
    period = {1: "M1", 5: "M5", 15: "M15", 30: "M30", 60: "H1", 240: "H4", 1440: "D1"}[minutes]
    return MQL.replace("int _Period = PERIOD_;", f"int _Period = PERIOD_{period};") + "typedef long long long64;\n#define long long long\n" + text + "\n#undef long\n" + MQL_MAIN


def ninja_to_cpp(text: str) -> str:
    text = re.sub(r"^\s*(using .*|#region.*|#endregion.*|\[.*\])$", "", text, flags=re.M)
    text = re.sub(r"namespace [\w.]+\s*\{(.*)\}\s*$", r"\1", text, flags=re.S)
    text = re.sub(r"public class (\w+) : Strategy\s*\{(.*)\}\s*$", r"struct \1 : Strategy {\2};", text, flags=re.S)
    text = re.sub(r"\{ get; set; \}", ";", text)
    text = re.sub(r"\b(private|public|protected|override) ", "", text).replace("const int BarMinutes", "static const int BarMinutes")
    text = re.sub(r"new double\[(\w+)\]", r"Arr<double>(\1)", text)
    text = re.sub(r"\bdouble\[\] ", "Arr<double> ", text)
    text = text.replace("double.NaN", "NaN_").replace("double.IsNaN", "std::isnan").replace("new DateTime", "DateTime")
    text = text.replace("DateTime.SpecifyKind", "SpecifyKind").replace("Time[0].Date", "Time[0].Day()")
    return NINJA + text + NINJA_MAIN


def compiler() -> str | None:
    """None on Windows: the stand-ins need the time zones of Linux and Mac. The exported text is the same everywhere, so it is judged there."""
    return None if os.name == "nt" else shutil.which("clang++") or shutil.which("g++")


def run_cpp(cpp: str, df, folder: Path, live: bool = False) -> tuple[list[tuple], int]:
    """(trades, number of orders sent). live: outside of the tester, with the default settings."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "a.cpp").write_text(cpp, "utf-8")
    exe = folder / "a.exe"  # Windows runs nothing without this ending, the others do not mind
    made = subprocess.run([compiler(), "-std=c++17", "-O0", "-w", "-o", str(exe), str(folder / "a.cpp")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert made.returncode == 0, made.stderr[:3000]
    seconds = (df["timestamp"].astype("int64") // 10**9).tolist() if str(df["timestamp"].dtype).startswith("datetime64[ns") else [int(t.timestamp()) for t in df["timestamp"]]
    (folder / "a.txt").write_text("\n".join(f"{t},{o!r},{h!r},{low!r},{c!r},{v!r}" for t, o, h, low, c, v in
                                           zip(seconds, *(df[k].tolist() for k in ("open", "high", "low", "close", "volume")), strict=True)))
    p = subprocess.run([str(exe), str(folder / "a.txt"), *(["live"] if live else [])], check=True, capture_output=True, text=True)
    rows = [x.split(",") for x in p.stdout.split()]
    return [(int(a), int(b), int(s), float(x), float(y), w) for a, b, s, x, y, w in rows], int(p.stderr.split()[-1])
