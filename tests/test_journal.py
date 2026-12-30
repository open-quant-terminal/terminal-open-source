"""Trade journal. Every file here is invented: layouts are those of the exports, names and trades are not real."""
import io
import json
import os
import stat
import zipfile
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import data, journal, prop
from openterminal.api import app
from openterminal.connectors import demo
from openterminal.journal import Fill, rounds

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def up(text, name="x.csv", **options):
    v = journal.upload(text if isinstance(text, bytes) else text.encode(), name)
    return journal.read(v["id"], options) if options else v


def asks(v):
    return {q["id"] for q in v["questions"]}


MT4 = """<html><head><title>Statement: 1 - X</title><script>alert(1)</script></head><body><table>
<tr><td colspan=13><b>Closed Transactions:</b></td></tr>
<tr><td>Ticket</td><td>Open Time</td><td>Type</td><td>Size</td><td>Item</td><td>Price</td><td>S / L</td><td>T / P</td>
<td>Close Time</td><td>Price</td><td>Commission</td><td>Taxes</td><td>Swap</td><td>Profit</td></tr>
<tr><td>1</td><td>2025.01.02 09:00:00</td><td>balance</td><td colspan=10>Deposit</td><td>10 000.00</td></tr>
<tr><td>2</td><td>2025.01.06 10:00:00</td><td>buy</td><td>0.10</td><td>eurusd</td><td>1.03000</td><td>0.00</td><td>0.00</td>
<td>2025.01.06 12:00:00</td><td>1.03100</td><td>-0.70</td><td>0.00</td><td>-0.20</td><td>10.00</td></tr>
<tr><td>3</td><td>2025.07.07 10:00:00</td><td>sell</td><td>1.00</td><td>eurusd</td><td>1.17000</td><td>0.00</td><td>0.00</td>
<td>2025.07.08 12:00:00</td><td>1.17200</td><td>-7.00</td><td>0.00</td><td>1.50</td><td>-200.00</td></tr>
<tr><td>4</td><td>2025.07.07 10:00:00</td><td>buy limit</td><td>1.00</td><td>eurusd</td><td>1.16000</td><td>0.00</td><td>0.00</td>
<td>2025.07.08 12:00:00</td><td>1.17200</td><td colspan=4>cancelled</td></tr>
<tr><td colspan=10>&nbsp;</td><td>-7.70</td><td>0.00</td><td>1.30</td><td>-190.00</td></tr>
<tr><td colspan=13><b>Open Trades:</b></td></tr>
<tr><td>Ticket</td><td>Open Time</td><td>Type</td><td>Size</td><td>Item</td><td>Price</td><td>S / L</td><td>T / P</td>
<td></td><td>Price</td><td>Commission</td><td>Taxes</td><td>Swap</td><td>Profit</td></tr>
<tr><td>5</td><td>2025.07.09 10:00:00</td><td>buy</td><td>9.00</td><td>eurusd</td><td>1.17</td><td>0</td><td>0</td><td></td><td>1.18</td><td>0</td><td>0</td><td>0</td><td>9000</td></tr>
</table></body></html>"""


def test_metatrader_4():
    v = up(MT4, "statement.htm")
    assert v["format"] == "mt4" and v["type"] == "html" and asks(v) == {"tz"} and v["questions"][0]["hint"] == "mt"
    with pytest.raises(ValueError, match="fuseau"):
        journal.save(v["id"], {})
    v = journal.read(v["id"], {"tz": "mt"})
    a, b = v["preview"]
    assert v["ready"] and v["rejected"] == [] and v["ignored"] == {"Mouvements d'argent": 1, "Ordres non exécutés et sous-totaux": 1, "Lignes sans trade (titres, totaux)": 2}
    assert (a["side"], a["net"], a["fees"]) == (1, pytest.approx(9.10), pytest.approx(0.90)) and a["entry_time"] == "2025-01-06T08:00:00+00:00"  # UTC+2 in winter
    assert (b["side"], b["net"]) == (-1, pytest.approx(-205.5)) and b["entry_time"] == "2025-07-07T07:00:00+00:00"  # UTC+3 in summer
    assert a["mult"] == pytest.approx(100_000) and v["summary"]["net"] == pytest.approx(-196.4)


def test_metatrader_5_french_utf16_hidden_cells():
    head = "".join(f"<th>{x}</th>" for x in ("Heure", "Position", "Symbole", "Type", "Volume", "Prix", "S / L", "T / P", "Heure", "Prix", "Commission", "Echange", "Profit"))
    row = "<tr><td>2025.02.03 10:00:00</td><td>77</td><td>US100</td><td>sell</td><td class=\"hidden\" colspan=\"8\"></td>"
    row += "<td>2</td><td>21 500.50</td><td></td><td></td><td>2025.02.03 11:30:00</td><td>21 480.50</td><td>-3.00</td><td>0.00</td><td>40.00</td></tr>"
    page = f"<html><table><tr><th colspan=13>Positions</th></tr><tr>{head}</tr>{row}</table></html>"
    v = up(page.encode("utf-16"), "ReportHistory.html", tz="+02:00")
    assert v["format"] == "mt5" and v["encoding"] == "utf-16" and v["ready"]
    assert v["preview"][0]["net"] == pytest.approx(37) and v["preview"][0]["entry"] == 21500.5 and v["preview"][0]["exit_time"] == "2025-02-03T09:30:00+00:00"


TRADOVATE = """symbol,_priceFormat,_priceFormatType,_tickSize,buyFillId,sellFillId,qty,buyPrice,sellPrice,pnl,boughtTimestamp,soldTimestamp,duration
MNQH5,-2,0,0.25,11,12,2,21000.00,21010.25,$41.00,01/14/2025 09:31:05,01/14/2025 09:33:05,2min
MNQH5,-2,0,0.25,14,13,1,21020.00,21000.00,$(40.00),01/14/2025 10:31:05,01/14/2025 10:30:00,1min 5sec
"""


def test_tradovate_sells_before_buying_is_a_short():
    v = up(TRADOVATE, tz="America/New_York")
    a, b = v["preview"]
    assert v["format"] == "tradovate" and v["date"] == "mdy" and [a["side"], b["side"]] == [1, -1]
    assert [a["net"], b["net"]] == [41, -40] and b["entry_time"] == "2025-01-14T15:30:00+00:00" and a["mult"] == 2
    assert any("Aucun frais" in w for w in v["warnings"]) and v["quality"]["score"] < 90


def test_day_or_month_is_asked_never_guessed():
    early = TRADOVATE.replace("01/14/", "01/04/")
    v = up(early, tz="UTC")
    assert "date" in asks(v) and v["preview"] == [] and not v["ready"] and v["questions"][0]["hint"] == "mdy"
    assert journal.read(v["id"], {"tz": "UTC", "date": "mdy"})["preview"][0]["exit_time"].startswith("2025-01-04")
    assert journal.read(v["id"], {"tz": "UTC", "date": "dmy"})["preview"][0]["exit_time"].startswith("2025-04-01")
    both = TRADOVATE.replace("01/14/2025 10", "14/01/2025 10")
    assert "date" in asks(up(both))


NINJA = """Trade number;Instrument;Account;Strategy;Market pos.;Qty;Entry price;Exit price;Entry time;Exit time;Entry name;Exit name;Profit;Cum. net profit;Commission;MAE;MFE;ETD;Bars
1;NQ 03-25;Sim101;;Long;1;21000,25;21010,25;14/01/2025 15:31:05;14/01/2025 15:40:00;Entry;Exit;196,00 €;196,00 €;4,00 €;0;0;0;4
2;NQ 03-25;Sim101;;Short;2;21010,00;21020,00;14/01/2025 16:31:05;14/01/2025 16:40:00;Entry;Exit;-408,00 €;-212,00 €;8,00 €;0;0;0;4
3;NQ 03-25;Sim101;;Long;1;21000,00;21001,00;15/01/2025 15:31:05;15/01/2025 15:40:00;Entry;Exit;16,00 €;-196,00 €;4,00 €;0;0;0;4
4;NQ 03-25;Sim101;;Long;3;21000,00;21007,00;16/01/2025 15:31:05;16/01/2025 15:40:00;Entry;Exit;408,00 €;212,00 €;12,00 €;0;0;0;4
5;NQ 03-25;Sim101;;Short;1;21000,00;21002,50;17/01/2025 15:31:05;17/01/2025 15:40:00;Entry;Exit;-54,00 €;158,00 €;4,00 €;0;0;0;4
"""


def test_ninjatrader_decimal_comma_and_net_result_read_in_the_prices():
    v = up(NINJA, tz="Europe/Paris")
    assert (v["format"], v["separator"], v["decimal"], v["date"], v["net"]) == ("ninjatrader", ";", ",", "dmy", True) and v["ready"]
    assert v["summary"]["net"] == pytest.approx(158) and v["summary"]["fees"] == pytest.approx(32) and v["preview"][0]["mult"] == pytest.approx(20)
    raw = up(NINJA.replace("196,00", "200,00").replace(";-408,00", ";-400,00").replace(";16,00", ";20,00").replace(";408,00", ";420,00").replace(";-54,00", ";-50,00"), tz="Europe/Paris")
    assert raw["net"] is False and raw["summary"]["net"] == pytest.approx(158)
    few = up("\n".join(NINJA.splitlines()[:3]), tz="Europe/Paris")
    assert asks(few) == {"net"}  # two trades prove nothing
    assert journal.read(few["id"], {"tz": "Europe/Paris", "net": False})["summary"]["net"] == pytest.approx(-224)


def test_projectx_offsets_in_the_dates():
    text = ("Id,ContractName,EnteredAt,ExitedAt,EntryPrice,ExitPrice,Fees,PnL,Size,Type,TradeDay,TradeDuration,Commissions\n"
            + "\n".join(f"{i},MESH5,01/{13 + i}/2025 09:30:00 -06:00,01/{13 + i}/2025 09:45:00 -06:00,5900.00,{5900 + d:.2f},{0.74 * n:.2f},{d * 5 * n:.2f},{n},Long,x,00:15:00,0.00"
                        for i, (d, n) in enumerate(((2, 1), (-1, 2), (3, 1), (.5, 4), (-2, 1), (1, 1)))))
    v = up(text)
    assert v["format"] == "projectx" and v["ready"] and v["net"] is False and v["preview"][0]["entry_time"] == "2025-01-13T15:30:00+00:00"
    assert v["summary"]["net"] == pytest.approx(5 * (2 - 2 + 3 + 2 - 2 + 1) - 0.74 * 10)


def test_rithmic_fills_with_a_title_line_and_zone_in_the_header():
    text = """Completed Orders
Account,Status,Buy/Sell,Qty To Fill,Symbol,Price Type,Limit Price,Qty Filled,Avg Fill Price,Create Time (CST),Update Time (CST)
A1,Filled,B,2,MNQH5,Market,,2,21000.00,01/14/2025 08:30:00,01/14/2025 08:30:01
A1,Cancelled,S,2,MNQH5,Limit,21050,0,,01/14/2025 08:31:00,01/14/2025 08:31:01
A1,Filled,S,1,MNQH5,Market,,1,21010.00,01/14/2025 08:32:00,01/14/2025 08:32:01
A1,Filled,S,1,MNQH5,Market,,1,21020.00,01/14/2025 08:33:00,01/14/2025 08:33:01
"""
    v = up(text)
    t = v["preview"][0]
    assert v["format"] == "rithmic" and v["tz"] == "America/Chicago" and v["ready"] and v["summary"]["trades"] == 1
    assert (t["size"], t["entry"], t["exit"], t["net"], t["entry_time"]) == (2, 21000, 21015, 60, "2025-01-14T14:30:01+00:00")
    v = journal.read(v["id"], {"group": "fifo"})
    assert [x["net"] for x in v["preview"]] == [20, 40]


def test_ctrader_wordy_dates_and_zone():
    text = """Symbol,Opening direction,Opening time (UTC+2),Closing time (UTC+2),Entry price,Closing price,Closing Quantity,Net $,Balance $
XAUUSD,Buy,15 Jan 2025 10:00:00.123,15 Jan 2025 11:00:00.456,2650.10,2655.10,0.10 Lots,49.30,1049.30
"""
    v = up(text)
    assert v["format"] == "ctrader" and v["tz"] == "+02:00" and v["ready"] and v["preview"][0]["exit_time"] == "2025-01-15T09:00:00.456000+00:00" and v["preview"][0]["net"] == 49.3


def test_interactive_brokers_statement():
    text = """Statement,Header,Field Name,Field Value
Statement,Data,Title,Activity Statement
Trades,Header,DataDiscriminator,Asset Category,Currency,Symbol,Date/Time,Quantity,T. Price,C. Price,Proceeds,Comm/Fee,Basis,Realized P/L,MTM P/L,Code
Trades,Data,Order,Stocks,USD,AAPL,"2025-01-14, 09:31:05","1,000",230.00,231,-230000,-5,230005,0,0,O
Trades,Data,Order,Stocks,USD,AAPL,"2025-01-14, 10:31:05","-1,000",231.00,231,231000,-7,-230005,988,0,C
Trades,SubTotal,,Stocks,USD,AAPL,,0,,,1000,-12,0,988,0,
Trades,Total,,Stocks,USD,,,,,,1000,-12,0,988,0,
Fees,Header,Subtitle,Currency,Date,Description,Amount
Fees,Data,Other Fees,USD,2025-01-15,Data,-10
"""
    v = up(text, tz="America/New_York")
    t = v["preview"][0]
    assert v["format"] == "ib" and v["ready"] and (t["net"], t["gross"], t["fees"], t["size"], t["currency"]) == (988, 1000, 12, 1000, "USD")


def test_tradingview_two_lines_per_trade():
    text = """Trade #,Type,Date and time,Signal,Price USD,Position size (qty),Position size (value),Net P&L USD,Net P&L %,Cumulative P&L USD
1,Exit long,2025-01-06 12:00,TP,102,10,1000,19.5,2,19.5
1,Entry long,2025-01-06 10:00,Buy,100,10,1000,19.5,2,19.5
2,Entry short,2025-01-07 10:00,Sell,100,10,1000,-10,2,9.5
"""
    v = up(text, tz="UTC", symbol="NVDA")
    assert v["format"] == "tradingview" and v["preview"][0]["net"] == 19.5 and v["preview"][0]["symbol"] == "NVDA" and v["preview"][0]["currency"] == "USD"
    assert v["rejected"][0]["line"] == 4 and "entrée ou la sortie" in v["rejected"][0]["reason"]


def test_binance_and_bybit():
    text = """Date(UTC),Pair,Side,Price,Executed,Amount,Fee
2025-01-05 10:00:00,BTCUSDT,SELL,100000,0.5BTC,50000USDT,50USDT
2025-01-06 10:00:00,BTCUSDT,BUY,100000,0.10000000BTC,10000USDT,0.0001BTC
2025-01-06 11:00:00,BTCUSDT,SELL,101000,0.09990000BTC,10089.9USDT,10.0899USDT
2025-01-07 10:00:00,ETHUSDT,BUY,3000,1ETH,3000USDT,0.004BNB
"""
    v = up(text)
    t = v["preview"][0]
    assert v["format"] == "binance_spot" and v["tz"] == "UTC" and v["summary"]["trades"] == 1 and v["rejected"][0]["line"] == 2 and "sans achat" in v["rejected"][0]["reason"]
    assert t["size"] == pytest.approx(0.0999) and t["fees"] == pytest.approx(10 + 10.0899) and t["gross"] == pytest.approx(99.9)
    assert any("BNB" in w for w in v["warnings"]) and v["open"][0]["symbol"] == "ETHUSDT"
    futures = """Time(UTC),Symbol,Side,Price,Quantity,Amount,Fee,Fee Coin,Realized Profit,Quote Asset
2025-01-06 10:00:00,BTCUSDT,SELL,100000,0.1,10000,4,USDT,0,USDT
2025-01-06 11:00:00,BTCUSDT,BUY,99000,0.1,9900,3.96,USDT,100,USDT
"""
    v = up(futures)
    assert v["format"] == "binance_futures" and v["preview"][0]["side"] == -1 and v["preview"][0]["net"] == pytest.approx(92.04)
    bybit = """Contracts,Closing Direction,Qty,Entry Price,Exit Price,Closed P&L,Exit Type,Trade Time(UTC+0)
BTCUSDT,Sell,0.1,100000,101000,88.9,Trade,2025-01-06 11:00:00
"""
    v = up(bybit)
    assert v["format"] == "bybit" and v["tz"] == "UTC" and v["preview"][0]["side"] == 1 and v["preview"][0]["entry_time"] is None and v["preview"][0]["net"] == 88.9


def test_unknown_titles_are_mapped_by_hand():
    text = "a;b;c;d;e;f\nDAX;long;1;14/01/2025 10:00;18000,5;18010,5\n"
    text += "DAX;court;1;14/01/2025 11:00;18000,5;18010,5\nDAX;???;1;14/01/2025 11:00;18000,5;18010,5\nDAX;long;x;14/01/2025 11:00;18000,5;18010,5\n"
    v = up(text)
    assert v["format"] == "generic" and "mapping" in asks(v)
    v = journal.read(v["id"], {"kind": "trades", "tz": "Europe/Paris", "mapping": {"symbol": 0, "side": 1, "size": 2, "exit_time": 3, "entry": 4, "exit": 5}})
    assert v["summary"]["trades"] == 1 and v["summary"]["net"] == 10
    assert [(r["line"], r["reason"][:7]) for r in v["rejected"]] == [(3, "Le sens"), (4, "Le sens"), (5, "Un nomb")]


def test_generic_titles_french_and_twice_the_same_line():
    text = "Ticket;Marché;Sens;Quantité;Date d'entrée;Date de sortie;Prix d'entrée;Prix de sortie;Résultat;Frais\n" + "\n".join(
        f"{i};DAX;Achat;1;13/01/2025 1{i}:00;13/01/2025 1{i}:30;18000,50;18010,50;10,00;1,00" for i in (1, 2, 2, 3))
    v = up(text, tz="Europe/Paris", net=False)
    assert v["ready"] and v["summary"]["trades"] == 3 and v["summary"]["net"] == 27 and v["rejected"][0]["reason"] == "Cette ligne est en double."


def test_numbers():
    n = journal.number
    assert [n("-$1,000"), n("($5)"), n("1 234,56 €", ","), n("1.234,56", ","), n("$(1,234.50)"), n("-$12.5"), n("1'234.5"), n("−5"), n("12-"), n("0.10 Lots"), n("1e-5")] == [
        -1000, -5, 1234.56, 1234.56, -1234.5, -12.5, 1234.5, -5, -12, 0.1, 1e-5]
    assert [n(x) for x in ("=1+1", "", "abc", "1.2.3", "1,23", "12,34.5", "@1", "nan", "inf", "0x10")] == [None] * 10
    assert [journal.decimal_of(x) for x in ("1,234", "1.234", "0.234", "1234.567", "1,234.5", "1.234,5", "1.234.567", "12", "1,2")] == ["?", "?", ".", ".", ".", ",", ",", "", ","]
    v = up("Symbol,Side,Qty,Price,Time\nX,buy,1,\"1,234\",2025-01-01 10:00\nX,sell,1,\"1,235\",2025-01-01 11:00\n", tz="UTC")
    assert asks(v) == {"decimal"}
    assert journal.read(v["id"], {"tz": "UTC", "decimal": ","})["summary"]["net"] == pytest.approx(0.001) and journal.read(v["id"], {"tz": "UTC", "decimal": "."})["summary"]["net"] == 1


def test_dates():
    w = lambda *a: journal.when(*a)[0].isoformat()  # noqa: E731
    assert w("20250114;093105") == "2025-01-14T09:31:05" and w("1/2/2025 9:05 PM", "mdy") == "2025-01-02T21:05:00" 
    assert w("01/02/25 12:30 AM", "dmy") == "2025-02-01T00:30:00" and w("Jan 5, 2025 10:00") == "2025-01-05T10:00:00" and w("5 févr. 2025 10:00") == "2025-02-05T10:00:00"
    assert w("2025-01-14T09:31:05.5Z") == "2025-01-14T09:31:05.500000+00:00" and w("1736846400") == "2025-01-14T09:20:00+00:00" and w("45671.5") == "2025-01-14T12:00:00"
    assert [journal.when(x, "dmy") for x in ("31/02/2025", "32/01/2025", "x", "14/13/2025", "2025-13-01", "1")] == [None] * 6
    assert [journal.date_order_of(x) for x in ("13/01/2025", "01/13/2025", "03/04/2025", "05/05/2025", "2025-01-02")] == ["dmy", "mdy", "?", "", ""]


def test_root_of_a_future():
    assert [journal.root(x) for x in ("NQH5", "MNQZ24",
            "NQ 03-25", "CON.F.US.MNQ.H25", "CME_MINI:NQ1!", "AAPL", "EURUSD", "US100", "BTCUSDT", "6EM5", "ES MAR25")] == ["NQ", "MNQ", "NQ", "MNQ", "NQ", None, None, None, None, "6E", "ES"]
    v = up("Symbol,Side,Qty,Price,Time\nXYZH5,buy,1,100.5,2025-01-01 10:00\nXYZH5,sell,1,101.5,2025-01-01 11:00\nES,buy,1,100.5,2025-01-01 10:00\nES,sell,1,101.5,2025-01-01 11:00\n", tz="UTC")
    assert [(q["symbol"], q["hint"]) for q in v["questions"]] == [("ES", 50), ("XYZH5", None)]
    assert journal.read(v["id"], {"tz": "UTC", "points": {"XYZH5": 25, "ES": 1}})["summary"]["net"] == 26


def test_a_hostile_file_stays_text(tmp_path):
    text = 'Symbol,Side,Qty,Price,Time,Comment\n'
    text += '"=cmd|\'/C calc\'!A0",buy,1,100.5,2025-01-01 10:00,<img src=x onerror=alert(1)>\n"=cmd|\'/C calc\'!A0",sell,1,101.5,2025-01-01 11:00,=HYPERLINK("http://x")\n'
    v = up(text, "<script>.csv", tz="UTC")
    said = json.dumps(v, ensure_ascii=False)
    assert "<" not in said and '"=' not in said and v["preview"][0]["symbol"].startswith("cmd")
    for bad in (b"", b"   ", b"%PDF-1.4", b"PK\x03\x04broken", b"hello", b"\x00\x01\x02" * 50):
        with pytest.raises(ValueError):
            journal.upload(bad, "x")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", '<!DOCTYPE x [<!ENTITY a "b">]><worksheet/>')
    with pytest.raises(ValueError, match="interdits"):
        journal.upload(b.getvalue(), "x.xlsx")
    with pytest.raises(KeyError):
        journal.load("../../keys")


def test_xlsx_without_any_library():
    rows = [["Symbol", "Side", "Qty", "Price", "Time"], ["X", "buy", 2, 100.5, 45671.5], ["X", "sell", 2, 101.5, 45671.75]]
    words = ["Symbol", "Side", "Qty", "Price", "Time", "X", "buy", "sell"]
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'

    def cell(r, c, v):
        ref = f"{'ABCDE'[c]}{r + 1}"
        return f'<c r="{ref}" t="s"><v>{words.index(v)}</v></c>' if isinstance(v, str) else f'<c r="{ref}"><f>1+1</f><v>{v}</v></c>'
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{w}</t></si>" for w in words) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>"
                   + "".join(f'<row r="{r + 1}">' + "".join(cell(r, c, v) for c, v in enumerate(row)) + "</row>" for r, row in enumerate(rows)) + "</sheetData></worksheet>")
    v = up(b.getvalue(), "x.xlsx", tz="UTC")
    assert v["ready"] and v["preview"][0]["net"] == 2 and v["preview"][0]["exit_time"] == "2025-01-14T18:00:00+00:00"


# ---------------------------------------------------------------- fills to trades

def fill(k, side, size, price, fees=0.0, pnl=None, symbol="X"):
    return Fill(k, symbol, side, size, price, T0 + timedelta(minutes=k), fees, pnl)


def test_scale_in_partial_exit_and_reversal_by_hand():
    f = [fill(0, 1, 1, 100, 1), fill(1, 1, 1, 110, 1), fill(2, -1, 1, 120, 1), fill(3, -1, 3, 90, 3), fill(4, 1, 1, 80, 1), fill(5, 1, 5, 70, 5)]
    lots, still, _ = rounds(f, "fifo")
    assert [(t["side"], t["size"], t["entry"], t["exit"], t["gross"], t["fees"]) for t in lots] == [(1, 1, 100, 120, 20, 2), (1, 1, 110, 90, -20, 2), (-1, 1, 90, 80, 10, 2), (-1, 1, 90, 70, 20, 2)]
    whole, _, _ = rounds(f)
    assert [(t["side"], t["size"], t["entry"], t["exit"], t["gross"], t["fees"]) for t in whole] == [(1, 2, 105, 105, 0, 4), (-1, 2, 90, 75, 30, 4)]
    assert still[0]["size"] == 4 and still[0]["entry"] == 70 and whole[0]["exit_time"] == T0 + timedelta(minutes=3)


@pytest.mark.parametrize("group", ["position", "fifo"])
def test_random_fills_keep_the_money(group):
    """Independent count: cash moved by the orders plus what is still held at cost must equal the results."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        f = [fill(k, int(rng.choice([-1, 1])), float(rng.integers(1, 6)), float(rng.integers(90, 111)), float(rng.random()), symbol=str(rng.choice(["A", "B"]))) for k in range(60)]
        trades, still, _ = rounds(f, group)
        cash = -sum(x.side * x.size * x.price for x in f) + sum(s["side"] * s["size"] * s["entry"] for s in still)
        assert sum(t["gross"] for t in trades) == pytest.approx(cash)
        assert sum(t["size"] for t in trades) * 2 + sum(s["size"] for s in still) == pytest.approx(sum(x.size for x in f))
        assert all(t["entry_time"] <= t["exit_time"] for t in trades)
    reported = [fill(0, 1, 2, 100), fill(1, 1, 2, 100), fill(2, -1, 3, 110, pnl=33.0), fill(3, -1, 2, 90, pnl=-8.0)]
    assert sum(t["gross"] for t in rounds(reported, group)[0]) == pytest.approx(25)


# ---------------------------------------------------------------- storage and analysis

def test_save_merge_and_rights():
    v = up(TRADOVATE, "a.csv", tz="America/New_York")
    s = journal.save(v["id"], {"tz": "America/New_York"}, "Mes trades")
    more = TRADOVATE + "MNQH5,-2,0,0.25,21,22,1,21000.00,21001.00,$2.00,01/15/2025 09:31:05,01/15/2025 09:33:05,2min\n"
    v = up(more, "b.csv")
    again = journal.save(v["id"], {"tz": "America/New_York"}, into=s["id"])
    assert (again["added"], again["already"], again["trades"]) == (1, 2, 3) and again["name"] == "Mes trades"
    f = data.home() / "journal" / f"{s['id']}.json"
    assert os.name == "nt" or stat.S_IMODE(f.stat().st_mode) == 0o600
    assert [p.name for p in (data.home() / "journal").iterdir()] == [f.name]  # the file itself is not kept
    assert journal.journals()[0]["trades"] == 3
    journal.remove(s["id"])
    assert journal.journals() == []


def trades(net, start=T0, gap=60, hold=10, **more):
    out = []
    for i, x in enumerate(net):
        a = start + timedelta(minutes=gap * i)
        out.append({"symbol": "X", "currency": "USD", "side": 1, "size": 1.0, "entry": 100.0, "exit": 100.0 + x, "gross": float(x), "fees": 0.0, "net": float(x), "mult": 1.0,
                    "entry_time": a.isoformat(), "exit_time": (a + timedelta(minutes=hold)).isoformat(), **{k: v[i] for k, v in more.items()}})
    return out


def test_figures_by_hand():
    a = journal.analyse(trades([10, -5, 0, 20, -10]))
    assert (a["net"], a["win_rate"], a["average_win"], a["average_loss"], a["profit_factor"], a["max_drawdown"], a["median"]) == (15, 0.4, 15, -7.5, 2, 10, 0)
    assert "trop peu" in a["say"] and a["average_low"] is None and a["monte_carlo"] is None
    t = trades([8, -7, 1])
    for x in t:
        x["fees"], x["net"] = 2.0, x["gross"] - 2
    c = journal.analyse(t)["costs"]
    assert c["per_trade"] == 2 and c["of_gains"] == pytest.approx(6 / 9) and c["turned_negative"] == 1
    t = trades([1, 2]) + [{**trades([5])[0], "currency": "EUR"}]
    assert journal.analyse(t)["net"] == 3 and journal.analyse(t, currency="EUR")["net"] == 5


def test_noise_proves_nothing_and_an_edge_is_seen():
    rng = np.random.default_rng(0)
    wrong = sum(bool((lambda c: c[0] > 0 or c[1] < 0)(journal.interval(rng.standard_t(5, 200), 1000, s))) for s in range(300))
    assert wrong <= 27  # 5% expected, a little more for a resampling
    seen = sum(journal.interval(rng.standard_t(5, 200) + 0.4, 1000, s)[0] > 0 for s in range(50))
    assert seen >= 45
    hours = np.tile(np.arange(10), 20)
    ps = np.array([journal.luck(rng.standard_t(4, 200), hours, 200, s) for s in range(200)])
    assert 0.01 <= (ps <= 0.05).mean() <= 0.10 and 0.4 < ps.mean() < 0.6
    assert journal.luck(rng.standard_t(4, 200) + 2.0 * (hours == 3), hours) < 0.01


def test_groups_hours_and_clock():
    a = journal.analyse(trades(np.arange(48)), clock="America/New_York")
    h = {r["key"]: r for r in a["by"]["hour"]["rows"]}
    assert h[19]["net"] == 0 + 24 and h[19]["n"] == 2 and not h[19]["enough"]  # midnight UTC is 7 pm in New York
    assert a["by"]["duration"]["rows"][0]["label"] == "5 à 15 min" and a["by"]["weekday"]["rows"][0]["key"] == 1
    assert journal.analyse(trades(np.arange(48)), clock="+02:00")["by"]["hour"]["rows"][2]["net"] == 0 + 24


def test_after_a_loss_and_busy_days():
    rng = np.random.default_rng(1)
    net, size = [], []
    for i in range(400):
        lost = i and net[-1] < 0
        size.append(2.0 if lost else 1.0)
        net.append(rng.normal(-3 if lost else 2, 4))
    t = trades(net, gap=12, size=size)
    h = journal.analyse(t)["habits"]
    lost = np.array(net[:-1]) < 0
    assert h["after_loss"]["n"] == lost.sum() and h["after_loss"]["mean"] == pytest.approx(np.array(net[1:])[lost].mean()) and h["after_loss"]["wait"] == 2 and h["p"] < 0.01 and h["p_size"] < 0.01
    assert h["after_loss"]["size"] == 2 * h["after_win"]["size"] and h["revenge"]["n"] == sum(a == 1 and b == 2 for a, b in zip(size, size[1:], strict=False))
    days = trades(np.ones(60), gap=1440) + trades(-np.ones(20), start=T0 + timedelta(days=70), gap=15)
    b = journal.analyse(days)["habits"]["busy"]
    assert b["days"] == 1 and b["on"]["n"] == 20 and b["other"]["mean"] == 1 and b["usual"] == 1
    quiet = journal.analyse(trades(rng.normal(0, 1, 400), gap=12))["habits"]
    assert quiet["p"] > 0.01


def test_excursions_against_a_plain_loop():
    bars = demo("T", "5m", 3000)
    rng, t = np.random.default_rng(2), []
    for i in range(100, 2900, 60):
        j, s = i + int(rng.integers(0, 20)), int(rng.choice([-1, 1]))
        a, b = float(bars["open"].iloc[i]), float(bars["close"].iloc[j])
        t.append({"symbol": "X", "currency": "", "side": s, "size": 2.0, "entry": a, "exit": b, "gross": (b - a) * s * 2 * 5, "fees": 0.0, "net": (b - a) * s * 2 * 5, "mult": 5.0,
                  "entry_time": bars["timestamp"].iloc[i].isoformat(), "exit_time": (bars["timestamp"].iloc[j] + pd.Timedelta(minutes=5)).isoformat(), "_": (i, j)})
    e = journal.excursions(t, bars)
    assert e["covered"] == len(t)
    for r in e["rows"]:
        x = t[r["i"]]
        i, j = x["_"]
        moves = [x["side"] * (p - x["entry"]) for k in range(i, j + 1) for p in (bars["low"].iloc[k], bars["high"].iloc[k])]
        assert r["mae"] == pytest.approx(min(0, *moves)) and r["mfe_money"] == pytest.approx(10 * max(0, *moves))
        assert r["mae_money"] <= min(0, x["net"]) + 1e-9
    early = []  # exit times rounded to the opening of the bar: that bar is not read, its price was traded all the same
    for x in t:
        i, j = x["_"]
        out = float(bars["low" if x["side"] > 0 else "high"].iloc[j]) if j % 2 else float(bars["high" if x["side"] > 0 else "low"].iloc[j])
        g = (out - x["entry"]) * x["side"] * 10
        early.append({**x, "exit": out, "gross": g, "net": g - 1, "fees": 1.0, "exit_time": bars["timestamp"].iloc[j].isoformat()})
    e = journal.excursions(early, bars)
    assert e["covered"] == len(t) and all(r["mae_money"] <= early[r["i"]]["gross"] <= r["mfe_money"] for r in e["rows"]) and 0 < e["kept"] <= 1
    late = [{**x, "entry_time": (pd.Timestamp(x["entry_time"]) + pd.Timedelta(hours=3)).isoformat(), "exit_time": (pd.Timestamp(x["exit_time"]) + pd.Timedelta(hours=3)).isoformat()} for x in t]
    with pytest.raises(ValueError, match=r"décalées de \+3 h"):
        journal.excursions(late, bars)
    with pytest.raises(ValueError, match="ne sont pas ceux"):
        journal.excursions([{**x, "entry": x["entry"] * 2} for x in t], bars)


def test_account_rules_replayed_on_the_real_days():
    day = 1440
    r = journal.analyse(trades([300] * 40, gap=day), cash=10_000, rules=prop.Rules(targets=(0.10,), max_loss=0.10, daily_loss=0.05, min_days=4))["prop"]
    assert r["real"] == {"state": "passed", "phase": 1, "phases": 1, "days": 4, "date": "2025-01-04"} and r["drawn"]["pass"] == 1
    net = [100, 100, -600] + [100] * 30
    r = journal.analyse(trades(net, gap=day), cash=10_000, rules=prop.Rules(targets=(0.10,), max_loss=0.10, daily_loss=0.05))["prop"]["real"]
    assert r["state"] == "daily_loss" and r["days"] == 3
    r = journal.analyse(trades([-60, 10] * 20, gap=day), cash=10_000, rules=prop.Rules(targets=(0.10,), max_loss=0.04, daily_loss=0))["prop"]["real"]
    assert r["state"] == "total_loss" and r["days"] == 15  # 8 losses of 60 less 7 gains of 10
    r = journal.analyse(trades([1] * 20, gap=day), cash=10_000, rules=prop.Rules(targets=(0.10,), max_loss=0.04, daily_loss=0))["prop"]
    assert r["real"]["state"] == "running" and r["drawn"] is None
    a = journal.analyse(trades([-600] * 20, gap=day), cash=10_000)
    assert a["monte_carlo"] is None and "Ce capital est trop petit" in a["notes"][0]


def test_routes(bars):
    web = TestClient(app)
    v = web.post("/api/journal/upload", files={"file": ("a.csv", TRADOVATE)}).json()
    assert web.post(f"/api/journal/draft/{v['id']}/save", json={}).status_code == 400
    v = web.post(f"/api/journal/draft/{v['id']}", json={"options": {"tz": "UTC"}}).json()
    s = web.post(f"/api/journal/draft/{v['id']}/save", json={"options": {"tz": "UTC"}, "name": "A"}).json()
    assert web.get("/api/journal").json()[0]["id"] == s["id"] and len(web.get(f"/api/journal/{s['id']}").json()["trades"]) == 2
    a = web.post(f"/api/journal/{s['id']}/analysis", json={"clock": "Europe/Paris", "cash": 50000, "rules": {}}).json()
    assert a["net"] == 1 and a["trades"] == 2
    data.save("d", bars)
    assert web.post(f"/api/journal/{s['id']}/analysis", json={"dataset": "d"}).status_code == 400
    assert web.post(f"/api/journal/{s['id']}/analysis", json={"clock": "Mars"}).status_code == 400
    assert web.post("/api/journal/draft/none", json={}).status_code == 400
    assert web.post(f"/api/journal/{s['id']}/remove").json() == []
