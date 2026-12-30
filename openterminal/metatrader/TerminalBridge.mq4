//+------------------------------------------------------------------+
//| Terminal Open Source - price bridge                               |
//| Writes the bars of this chart to MetaTrader's shared folder.      |
//| It never sends, changes or closes an order.                       |
//| Install: File > Open Data Folder > MQL4/Experts, then drag it on  |
//| each chart you want to see in the terminal.                       |
//+------------------------------------------------------------------+
#property copyright "Terminal Open Source, MIT"
#property version   "1.00"
#property strict

enum ServerClock { EuropeanBroker = 0, FixedOffset = 1 };
input int         Bars_To_Send = 5000;            // Number of bars
input ServerClock Clock        = EuropeanBroker;  // European broker: GMT+2, GMT+3 in the US summer
input double      Offset_Hours = 0;               // Hours ahead of GMT, for "fixed offset" only

double   last_price = 0;
datetime last_bar   = 0;

string Frame()
  {
   switch(Period())
     {
      case PERIOD_M1:  return "1m";
      case PERIOD_M5:  return "5m";
      case PERIOD_M15: return "15m";
      case PERIOD_M30: return "30m";
      case PERIOD_H1:  return "1h";
      case PERIOD_H4:  return "4h";
      case PERIOD_D1:  return "1d";
     }
   return "";
  }

datetime NthSunday(int year, int month, int n)
  {
   datetime first = StringToTime(StringFormat("%04d.%02d.01 00:00", year, month));
   MqlDateTime d;
   TimeToStruct(first, d);
   return first + (((7 - d.day_of_week) % 7) + 7 * (n - 1)) * 86400;
  }

// Seconds between the broker's clock and GMT at that bar, summer time included.
int Shift(datetime t)
  {
   if(Clock == FixedOffset) return (int)(Offset_Hours * 3600);
   MqlDateTime d;
   TimeToStruct(t, d);
   bool summer = t >= NthSunday(d.year, 3, 2) && t < NthSunday(d.year, 11, 1);
   return summer ? 10800 : 7200;
  }

void Send()
  {
   string tf = Frame();
   if(tf == "") return;
   MqlRates r[];
   ArraySetAsSeries(r, false);
   int n = CopyRates(Symbol(), (ENUM_TIMEFRAMES)Period(), 0, Bars_To_Send, r);
   if(n < 2) return;
   if(r[n - 1].close == last_price && r[n - 1].time == last_bar) return;
   string name = Symbol();
   string bad[] = {"/", "\\", ":", "*", "?", "|", " ", "<", ">"};
   for(int k = 0; k < ArraySize(bad); k++) StringReplace(name, bad[k], "_");
   string path = "terminal-open-source\\" + name + "_" + tf;
   int f = FileOpen(path + ".tmp", FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(f == INVALID_HANDLE) { Print("Terminal bridge: cannot write, error ", GetLastError()); return; }
   int digits = (int)SymbolInfoInteger(Symbol(), SYMBOL_DIGITS);
   FileWriteString(f, "time,open,high,low,close,volume\r\n");
   for(int i = 0; i < n; i++)
      FileWriteString(f, IntegerToString((long)r[i].time - Shift(r[i].time)) + "," + DoubleToString(r[i].open, digits) + "," + DoubleToString(r[i].high, digits) + ","
                      + DoubleToString(r[i].low, digits) + "," + DoubleToString(r[i].close, digits) + "," + IntegerToString((long)r[i].tick_volume) + "\r\n");
   FileWriteString(f, "#end\r\n");
   FileClose(f);
   if(!FileMove(path + ".tmp", FILE_COMMON, path + ".csv", FILE_COMMON | FILE_REWRITE)) return;
   last_price = r[n - 1].close;
   last_bar = r[n - 1].time;
   Comment("Terminal Open Source: ", n, " bars sent, ", TimeToString(TimeLocal(), TIME_SECONDS));
  }

int OnInit()
  {
   if(Frame() == "") { Alert("Terminal bridge: use M1, M5, M15, M30, H1, H4 or D1"); return INIT_FAILED; }
   FolderCreate("terminal-open-source", FILE_COMMON);
   EventSetTimer(1);
   Send();
   return INIT_SUCCEEDED;
  }

void OnTimer() { Send(); }
void OnTick()  { }
void OnDeinit(const int reason) { EventKillTimer(); Comment(""); }
