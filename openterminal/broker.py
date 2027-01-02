"""Orders sent to a broker's DEMO account, driven by a live session.

Only demo addresses are written here: with this code, no order can reach a real-money account.

Rules that keep it predictable:
- nothing is armed by default, and everything is disarmed each time the terminal starts;
- arming never joins a move already under way: the first order waits for the next change of signal;
- one decision per closed bar, saved before the order leaves, so a crash can skip an order but never repeat it;
- a close that fails is tried again until the account is flat;
- a late bar (computer asleep) can close a position, never open one;
- the position size is capped by the amount the user typed, and a daily loss limit closes and disarms.
"""
from __future__ import annotations

import json
import math
import threading
import time
from datetime import UTC, datetime
from urllib.parse import quote

import httpx

from . import paper
from .connectors import ALPACA_KEYS, OANDA, OANDA_KEYS, alpaca_headers, get_key, has_key, oanda_headers
from .data import TIMEFRAMES, home, swap
from .rules import moving

ALPACA = "https://paper-api.alpaca.markets"
_lock = threading.RLock()


class BrokerError(RuntimeError):
    pass


class _Http:
    def __init__(self, base: str, headers: dict, transport=None):
        self.http = httpx.Client(base_url=base, headers=headers, timeout=20, transport=transport)

    def call(self, method: str, path: str, missing_ok: bool = False, **kw):
        try:
            r = self.http.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise BrokerError(f"broker unreachable ({type(e).__name__})") from e
        if r.status_code == 404 and missing_ok:
            return None
        if r.status_code >= 400:
            try:
                body = r.json()
                why = body.get("message") or body.get("errorMessage") or ""
            except ValueError:
                why = ""
            raise BrokerError(f"broker refused ({r.status_code}) {why}".strip())
        return r.json() if r.content else {}


class Alpaca(_Http):
    name, keys, pause = "Alpaca paper", ALPACA_KEYS, 0.25

    def __init__(self, transport=None):
        super().__init__(ALPACA, alpaca_headers(), transport)

    def account(self) -> dict:
        a = self.call("GET", "/v2/account")
        return {"equity": float(a["equity"]), "currency": a["currency"], "blocked": bool(a.get("trading_blocked"))}

    def check(self, symbol: str) -> None:
        a = self.call("GET", f"/v2/assets/{quote(symbol, safe='')}")
        if not a.get("tradable"):
            raise BrokerError(f"{symbol} cannot be traded")

    def position(self, symbol: str) -> float:
        p = self.call("GET", f"/v2/positions/{quote(symbol, safe='')}", missing_ok=True)
        if not p:
            return 0.0
        return abs(float(p["qty"])) * (-1 if p["side"] == "short" else 1)

    def flatten(self, symbol: str) -> None:
        for o in self.call("GET", "/v2/orders", params={"status": "open", "symbols": symbol, "nested": "false"}):
            self.call("DELETE", f"/v2/orders/{o['id']}", missing_ok=True)
        for _ in range(20):  # shares stay reserved by the stop until its cancellation is done
            if not self.call("GET", "/v2/orders", params={"status": "open", "symbols": symbol, "nested": "false"}):
                break
            time.sleep(self.pause)
        self.call("DELETE", f"/v2/positions/{quote(symbol, safe='')}", missing_ok=True)

    def open(self, symbol: str, side: int, size: float, price: float, stop: float, goal: float, ref: str) -> float:
        qty = math.floor(size)
        if qty < 1:
            raise BrokerError("the amount allowed is smaller than one share")
        d = 2 if price >= 1 else 4
        body = {"symbol": symbol, "qty": str(qty), "side": "buy" if side > 0 else "sell", "type": "market", "time_in_force": "gtc", "client_order_id": ref}
        if stop > 0:
            body["stop_loss"] = {"stop_price": f"{price - side * stop:.{d}f}"}
        if goal > 0:
            body["take_profit"] = {"limit_price": f"{price + side * goal:.{d}f}"}
        if stop > 0 or goal > 0:
            body["order_class"] = "bracket" if stop > 0 and goal > 0 else "oto"
        self.call("POST", "/v2/orders", json=body)
        return qty


class Oanda(_Http):
    name, keys = "OANDA practice", OANDA_KEYS

    def __init__(self, transport=None):
        super().__init__(OANDA, oanda_headers(), transport)
        self.root = f"/v3/accounts/{quote(get_key(OANDA_KEYS[1]), safe='')}"

    def account(self) -> dict:
        a = self.call("GET", f"{self.root}/summary")["account"]
        return {"equity": float(a["NAV"]), "currency": a["currency"], "blocked": False}

    def _instrument(self, symbol: str) -> dict:
        found = self.call("GET", f"{self.root}/instruments", params={"instruments": symbol})["instruments"]
        if not found:
            raise BrokerError(f"unknown instrument: {symbol}")
        return found[0]

    def check(self, symbol: str) -> None:
        self._instrument(symbol)
        cur = self.account()["currency"]
        if symbol.split("_")[-1] != cur:  # otherwise the size cap would be in another currency than the one typed
            raise BrokerError(f"only instruments quoted in {cur} are supported on this account")

    def position(self, symbol: str) -> float:
        p = self.call("GET", f"{self.root}/positions/{quote(symbol, safe='')}", missing_ok=True)
        return float(p["position"]["long"]["units"]) + float(p["position"]["short"]["units"]) if p else 0.0

    def flatten(self, symbol: str) -> None:
        held = self.position(symbol)
        if held:
            r = self.call("PUT", f"{self.root}/positions/{quote(symbol, safe='')}/close", json={"longUnits" if held > 0 else "shortUnits": "ALL"})
            self._filled(r, "longOrder" if held > 0 else "shortOrder")

    @staticmethod
    def _filled(r: dict, prefix: str) -> None:
        if f"{prefix}CancelTransaction" in r:
            raise BrokerError(f"order cancelled by the broker: {r[f'{prefix}CancelTransaction'].get('reason', '')}")

    def open(self, symbol: str, side: int, size: float, price: float, stop: float, goal: float, ref: str) -> float:
        info = self._instrument(symbol)
        d, u = int(info["displayPrecision"]), int(info["tradeUnitsPrecision"])
        units = math.floor(size * 10**u) / 10**u
        if units < float(info.get("minimumTradeSize", 1)):
            raise BrokerError("the amount allowed is smaller than the minimum size")
        order = {"type": "MARKET", "instrument": symbol, "units": f"{side * units:.{u}f}", "timeInForce": "FOK", "positionFill": "DEFAULT",
                 "clientExtensions": {"id": ref}}
        if stop > 0:
            order["stopLossOnFill"] = {"price": f"{price - side * stop:.{d}f}"}
        if goal > 0:
            order["takeProfitOnFill"] = {"price": f"{price + side * goal:.{d}f}"}
        self._filled(self.call("POST", f"{self.root}/orders", json={"order": order}), "order")
        return units


BROKERS = {"alpaca": Alpaca, "oanda": Oanda}


def available() -> list[dict]:
    return [{"id": k, "name": b.name, "ready": all(map(has_key, b.keys))} for k, b in BROKERS.items()]


def connect(name: str):
    if name not in BROKERS:
        raise ValueError("this source has no demo account: use Alpaca or OANDA")
    return BROKERS[name]()


# ---------------------------------------------------------------- links between a session and a demo account

def _file():
    return home() / "links.json"


def links() -> dict[str, dict]:
    return json.loads(_file().read_text()) if _file().exists() else {}


def _save(sid: str, link: dict) -> None:
    with _lock:
        all_ = links()
        all_[sid] = link
        tmp = _file().with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(all_))
        swap(tmp, _file())


def _note(link: dict, text: str) -> None:
    link["log"] = [*link.get("log", []), {"at": datetime.now(UTC).isoformat(timespec="seconds"), "text": text}][-200:]


def disarm_all() -> None:
    with _lock:
        for sid, link in links().items():
            if link["armed"]:
                link["armed"] = False
                _note(link, "Disarmed: the terminal restarted")
                _save(sid, link)


def arm(sid: str, max_amount: float, max_loss: float, broker=None) -> dict:
    s = paper.sessions().get(sid)
    if s is None:
        raise KeyError("unknown session")
    if s.get("stopped"):
        raise ValueError("this session is stopped")
    if moving(s["spec"]):
        raise ValueError("this strategy has exits the demo orders cannot follow (trailing stop, breakeven, partial exits, hours or limits): keep it in paper trading")
    if not (max_amount > 0 and max_loss > 0):
        raise ValueError("a maximum amount and a maximum daily loss are required")
    b, symbol = broker or connect(s["connector"]), s["symbol"].upper()
    with _lock:
        if any(k != sid and v["armed"] and v["connector"] == s["connector"] and v["symbol"] == symbol for k, v in links().items()):
            raise ValueError(f"another session already trades {symbol} on this account")
        b.check(symbol)
        acc = b.account()
        if acc["blocked"]:
            raise BrokerError("trading is blocked on this account")
        if b.position(symbol):
            raise ValueError(f"the demo account already holds {symbol}: close it first")
        view = paper.refresh(sid)
        link = {**links().get(sid, {}), "armed": True, "connector": s["connector"], "symbol": symbol, "max_amount": max_amount, "max_loss": max_loss,
                "currency": acc["currency"], "target": view["next_order"], "bar": view["last_bar"], "day": datetime.now(UTC).date().isoformat(),
                "day_equity": acc["equity"], "equity": acc["equity"], "error": None}
        _note(link, f"Armed on {b.name}. Waiting for the next change of signal")
        _save(sid, link)
    return link


def disarm(sid: str, close: bool = True, broker=None, why: str = "Disarmed by the user") -> dict:
    """Disarms first, whatever happens next: the switch must work even if the broker does not answer."""
    with _lock:
        link = links().get(sid)
        if link is None:
            raise KeyError("this session is not linked")
        link["armed"] = False
        _note(link, why)
        _save(sid, link)
        if close:
            try:
                (broker or connect(link["connector"])).flatten(link["symbol"])
                _note(link, "Closing order sent")
                link["error"] = None
            except (BrokerError, PermissionError) as e:
                link["error"] = f"POSITION MAY STILL BE OPEN: {e}"
                _note(link, link["error"])
            _save(sid, link)
    return link


def amount(view: dict, equity: float, link: dict) -> float:
    """Units to trade: the risk of the session when there is a stop, always under the cap."""
    price, stop = view["last_price"], view["next_stop"]
    cap = min(link["max_amount"], equity) / price
    return min(cap, equity * view.get("risk", 0.01) / stop) if stop > 0 else cap


def tick(sid: str, broker=None, view: dict | None = None, now: datetime | None = None, patience: float = 15) -> dict | None:
    with _lock:
        link, s = links().get(sid), paper.sessions().get(sid)
        if not link or not link["armed"] or not s:
            return link
        now = now or datetime.now(UTC)
        try:
            b = broker or connect(link["connector"])
            acc = b.account()
            link["equity"], link["error"] = acc["equity"], None
            if link["day"] != now.date().isoformat():
                link.update(day=now.date().isoformat(), day_equity=acc["equity"])
            if acc["equity"] <= link["day_equity"] - link["max_loss"]:
                _save(sid, link)
                return disarm(sid, True, b, f"Daily loss limit reached: {acc['equity'] - link['day_equity']:.2f} {link['currency']}")
            if link.get("closing"):  # a close that failed is tried again until the account is flat, once a minute
                if not b.position(link["symbol"]):
                    link["closing"] = 0
                elif now.timestamp() - link["closing"] >= 60:
                    link["closing"] = now.timestamp()
                    _save(sid, link)
                    b.flatten(link["symbol"])
            view = view or paper.refresh(sid)
            want, bar = view["next_order"], view["last_bar"]
            if view["next_stop"] is None and want:
                want = 0  # stop requested but not computable yet
            again = want and view.get("fresh") and not view.get("open") and not link.get("closing") and not b.position(link["symbol"])  # new signal, same side, after a stop or a target
            if bar == link["bar"] or want == link["target"] and not again:
                link["bar"] = bar
                _save(sid, link)
                return link
            link.update(bar=bar, target=want)
            _save(sid, link)  # written before anything is sent
            if b.position(link["symbol"]):
                link["closing"] = now.timestamp()
                _save(sid, link)
                b.flatten(link["symbol"])
                _note(link, "Closing order sent")
                end = time.monotonic() + patience
                while b.position(link["symbol"]):
                    if time.monotonic() >= end:
                        raise BrokerError("the position is not closed yet (market closed?): no new position opened")
                    time.sleep(0.5)
                link["closing"] = 0
            if want:
                age = (now - datetime.fromisoformat(bar)).total_seconds() / TIMEFRAMES[s["tf"]]
                if age > 2.5:
                    _note(link, "Signal too old, no position opened")
                else:
                    size = b.open(link["symbol"], want, amount(view, acc["equity"], link), view["last_price"], view["next_stop"], view["next_goal"] or 0,
                                  f"{sid}-{int(datetime.fromisoformat(bar).timestamp())}")
                    _note(link, f"{'Buy' if want > 0 else 'Sell'} order sent: {size:g} {link['symbol']}")
        except (BrokerError, PermissionError) as e:
            link["error"] = str(e)
            _note(link, str(e))
        _save(sid, link)
        return link
