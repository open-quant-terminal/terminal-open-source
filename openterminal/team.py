"""Several strategies traded together on one account: who stays, how much each may risk, and the days the account lives.

Every size is replayed by the backtest engine, with the costs of its own market. The leverage of the account is shared between them."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import portfolio, prop
from .engine import Account, Costs, Result, backtest
from .indicators import Cache
from .strategy import signals

TWINS = 0.7    # above this correlation two strategies are the same bet: the weaker one leaves
BOOST = 4.0    # how much a calm mix may be enlarged to weigh as much as one strategy alone
FEWEST = 5     # strategies asked for before a mix is built
DAY = 86400


@dataclass
class Seat:
    """One strategy on its own market. `seal`: first bar kept aside; `last`: end of the prices it may ever read."""
    name: str
    dataset: str
    spec: dict
    cache: Cache
    costs: Costs
    account: Account
    a: int
    seal: int
    last: int
    kept: dict = field(default_factory=dict, repr=False)

    def result(self, size: float = 1.0, lever: float = 1.0, opened: bool = False) -> Result:
        """The same trades as the Backtest screen, with positions `size` times larger and `lever` of the leverage."""
        if "signals" not in self.kept:
            self.kept["signals"] = signals(self.spec, self.cache)
        b = self.last if opened else self.seal
        if ("bars", b) not in self.kept:
            self.kept["bars", b] = self.cache.df.iloc[self.a:b].reset_index(drop=True)
        account = prop.resized(self.account, size)
        return backtest(self.kept["bars", b], *(x[self.a:b] for x in self.kept["signals"]), self.costs, replace(account, max_leverage=account.max_leverage * lever))


@dataclass(frozen=True)
class Mix:
    """Who trades, and with what share of a full size and of the leverage."""
    seats: tuple[Seat, ...]
    sizes: tuple[float, ...]

    def result(self, scale: float = 1.0, opened: bool = False) -> Result:
        total = sum(self.sizes)
        return together([s.result(z * scale, z / total, opened) for s, z in zip(self.seats, self.sizes, strict=True)])


def alone(seat: Seat) -> Mix:
    return Mix((seat,), (1.0,))


def together(results: list[Result]) -> Result:
    """One account that follows every result at once, over the days they share. Each strategy starts the day on the balance of the account.

    Inside a day the worst points are added bar by bar: two falls hurt together only when they happen together. A long bar counts at its worst for as long as it lasts."""
    if len(results) == 1:
        return results[0]
    times = [pd.DatetimeIndex(r.timestamps).as_unit("s").asi8 for r in results]
    first, last = max(t[0] // DAY for t in times), min(t[-1] // DAY for t in times)
    if last - first < 30:
        raise ValueError("Ces stratégies n'ont pas assez de jours en commun. Prends des marchés dont les prix couvrent la même période.")
    grid = np.unique(np.concatenate([t[(t // DAY >= first) & (t // DAY <= last)] for t in times]))
    day = grid // DAY
    path = {k: np.zeros(len(grid)) for k in ("close", "worst", "best")}
    opens = np.zeros(len(grid), bool)
    for r, t in zip(results, times, strict=True):
        eq = np.asarray(r.equity, "float64")
        d = t // DAY
        head = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        start = np.repeat(np.r_[eq[0], eq[head[1:] - 1]], np.diff(np.r_[head, len(t)]))  # its own equity when the day of the bar begins
        i = np.searchsorted(t, grid, "right") - 1
        today = (i >= 0) & (d[i] == day) & (start[i] > 0)
        during = today & (grid < t[i] + int(np.median(np.diff(t))))
        with np.errstate(divide="ignore", invalid="ignore"):
            for k, v in (("close", eq), ("worst", r.worst), ("best", eq if r.best is None else r.best)):
                path[k] += np.where(today, np.where(during, v[i], eq[i]) / start[i] - 1, 0.0)
        entries = t[r.trades[:, 0].astype(int)]
        opens[np.searchsorted(grid, entries[(entries // DAY >= first) & (entries // DAY <= last)])] = True
    head = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    size = np.diff(np.r_[head, len(grid)])
    ends = np.maximum(1 + path["close"][np.r_[head[1:], len(grid)] - 1], 1e-9)
    base = np.repeat(np.r_[1.0, np.cumprod(ends)[:-1]], size) * results[0].equity[0]
    line = {k: np.maximum(base * (1 + v), 0.0) for k, v in path.items()}
    trades = np.zeros((int(opens.sum()), 8))
    trades[:, 0] = np.flatnonzero(opens)  # only when a trade was opened matters here
    return Result(pd.Series(pd.to_datetime(grid, unit="s", utc=True)), line["close"], line["worst"], np.zeros(len(grid)), trades, {}, line["best"])


def build(seats: list[Seat], method: str = "risk_parity") -> tuple[Mix, dict]:
    """Leaves out the strategies that repeat another one, then shares the risk. Reads the learned days only."""
    table = pd.concat([portfolio.daily(s.result()) for s in seats], axis=1, join="outer")
    first, last = max(s.first_valid_index() for _, s in table.items()), min(s.last_valid_index() for _, s in table.items())
    table = table.loc[first:last].fillna(0.0)
    if len(table) < 60:
        raise ValueError("Ces stratégies n'ont pas assez de jours en commun. Prends des marchés dont les prix couvrent la même période.")
    x = table.to_numpy()
    sd = x.std(axis=0)
    live = [i for i in range(len(seats)) if sd[i] > 1e-9]
    out = [{"name": seats[i].name, "dataset": seats[i].dataset, "why": "still", "twin": None, "correlation": None} for i in range(len(seats)) if i not in live]
    corr = np.eye(len(seats))
    if len(live) > 1:
        corr[np.ix_(live, live)] = np.corrcoef(x[:, live].T)
    stay: list[int] = []
    for i in sorted(live, key=lambda i: -x[:, i].mean() / sd[i]):
        near = max(stay, key=lambda j: corr[i, j], default=None)
        if near is not None and corr[i, near] > TWINS:
            out.append({"name": seats[i].name, "dataset": seats[i].dataset, "why": "twin", "twin": seats[near].name, "correlation": float(corr[i, near])})
        else:
            stay.append(i)
    stay.sort()
    if len(stay) < 2:
        raise ValueError("Ces stratégies prennent presque toutes les mêmes trades. Ajoute d'autres marchés ou d'autres styles.")
    x, sd = x[:, stay], sd[stay]
    w = portfolio.weights(x, method)
    boost = min(BOOST, float(sd.mean() / (x @ w).std()))  # the mix moves as much as one of its strategies did alone
    sizes = tuple(float(max(v * boost, 1e-4)) for v in w)
    c = corr[np.ix_(stay, stay)]
    return Mix(tuple(seats[i] for i in stay), sizes), {
        "kept": [{"name": seats[i].name, "dataset": seats[i].dataset, "weight": float(w[k]), "size": sizes[k]} for k, i in enumerate(stay)], "left": out, "days": len(table),
        "correlation": float((c.sum() - len(stay)) / (len(stay) * (len(stay) - 1))), "method": method}
