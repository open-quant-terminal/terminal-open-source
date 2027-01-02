"""Lets Claude, Codex or any MCP client read what is on screen and run tests.

It can read data and compute. It cannot see the API keys, start a paper session or send an order.
"""
from __future__ import annotations

import functools
import json

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import costs as costing
from . import data, robust, translate
from .api import Money, clean
from .indicators import CATALOG, Cache
from .optimize import ENGINES, optimize
from .report import split_at
from .strategy import run

server = MCPServer("terminal-open-source", instructions=(
    "Read current_view first: it says what the user is looking at. Results are historical simulations: always give the "
    "out-of-sample figures and the number of attempts next to any good result. The last 30% of the prices are kept unseen: "
    "a backtest stops before them unless `reveal` is true. Reveal once, when the strategy is final, and only if the user asks."))


def learned(cache: Cache, unseen: float = 0.3, reveal: bool = False) -> Cache:
    """The prices without the part kept aside."""
    b = split_at(cache, unseen=unseen, reveal=reveal)[1]
    return cache if b == len(cache.df) else Cache(cache.df.iloc[:b].reset_index(drop=True))


def tool(fn):
    """A wrong name or value must reach the assistant as a sentence, so that it can correct itself."""
    @functools.wraps(fn)
    def safe(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, KeyError) as e:
            raise ToolError(str(e).strip("'\"")) from e
    return server.tool()(safe)


@tool
def current_view() -> dict:
    """Dataset, indicators (with their latest values) and strategy the user has on screen."""
    f = data.home() / "view.json"
    if not f.exists():
        return {"empty": "nothing is open in the terminal"}
    v = json.loads(f.read_text())
    if not v.get("dataset"):
        return v
    cache = Cache(data.load(v["dataset"]))
    v["quality"] = data.quality(cache.df)
    for i in v["indicators"]:
        out = cache.get(i["name"], i.get("params"))
        i["last_values"] = {o: x[-5:].tolist() for o, x in zip(CATALOG[i["name"]].outputs, out, strict=True)}
    if v.get("strategy"):
        v["result"] = {"unseen_share_left_out": v.get("unseen", 0.3), **run(v["strategy"], learned(cache, v.get("unseen", 0.3)), **Money(**v["money"]).split(v["dataset"])).metrics}
    return clean(v)


@tool
def list_datasets() -> list[str]:
    """Names of the locally stored price series."""
    return data.names()


@tool
def get_bars(dataset: str, count: int = 100) -> list[dict]:
    """Latest closed bars (500 at most), oldest first, UTC."""
    df = data.load(dataset).tail(max(1, min(count, 500)))
    return json.loads(df.to_json(orient="records", date_format="iso"))


@tool
def compute_indicator(dataset: str, name: str, params: dict | None = None, count: int = 50) -> dict:
    """Latest values of one indicator. Call with an unknown name to get the list of names."""
    if name not in CATALOG:
        return {"available": sorted(CATALOG)}
    out = Cache(data.load(dataset)).get(name, params)
    return clean({o: v[-max(1, min(count, 500)):] for o, v in zip(CATALOG[name].outputs, out, strict=True)})


@tool
def strategy_language() -> str:
    """How to write a strategy: conditions, formulas, other timeframes, exits, hours, limits, and what the engine cannot do. Read it before writing or translating one."""
    return f"{translate.LANGUAGE}\n{translate.READING}\n{translate.CANNOT}"


@tool
def backtest_strategy(dataset: str, spec: dict, reveal: bool = False) -> dict:
    """Backtests a JSON strategy with the usual costs of this market, on the first 70% of the prices. The format is given by strategy_language."""
    r = run(spec, learned(Cache(data.load(dataset)), reveal=reveal), costing.suggest(dataset)[0])
    return clean({"unseen_part": "included" if reveal else "left out", "metrics": r.metrics, "last_trades": r.trades_table()[-20:]})


@tool
def optimize_strategy(dataset: str, spec: dict, engine: str = "bayes_tpe", budget: int = 100) -> dict:
    """Optimises on the first 70% and reports the unseen 30%. An unknown engine returns the list."""
    if engine not in ENGINES:
        return {"available": {k: v[0] for k, v in ENGINES.items()}}
    r = optimize(spec, Cache(data.load(dataset)), engine, min(budget, 500), costs=costing.suggest(dataset)[0])
    r.pop("history")
    return clean(r)


@tool
def check_strategy(dataset: str, spec: dict, tries: int = 1) -> dict:
    """Looks for the usual illusions: luck, costs, fragile settings, market regimes, other periods. Reads the first 70% of the prices only. `tries` = how many strategies were tried before this one."""
    r = robust.full(spec, learned(Cache(data.load(dataset))), costs=costing.suggest(dataset)[0], tries=max(1, tries))
    for k in ("time", "price", "kind"):
        r["regimes"].pop(k)
    return clean({k: r[k] for k in ("metrics", "checks", "passed", "regimes", "periods")})


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
