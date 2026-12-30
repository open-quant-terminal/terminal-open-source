"""From a strategy to a graph: the conditions, the wanted position and the stop distance, with the exact rules of strategy.py."""
from __future__ import annotations

from ..indicators import CATALOG, Cache
from ..strategy import PRICES, SIDES, validate
from .core import Graph, Unsupported, number
from .kernels import KERNELS


def settings(name: str, params: dict | None) -> dict:
    """Complete settings, with the types of the catalogue."""
    i = CATALOG[name]
    unknown = set(params or {}) - set(i.params)
    if unknown:
        raise ValueError(f"{name} : réglage inconnu {', '.join(sorted(unknown))}")
    return {k: type(v)((params or {}).get(k, v)) for k, v in i.params.items()}


def operand(g: Graph, x) -> tuple[str, int]:
    """(series or number, lag)."""
    if isinstance(x, (int, float)):
        return number(x), 0
    if isinstance(x, str):
        return x, 0
    name, p = x["ind"], settings(x["ind"], x.get("p"))

    def make():
        if name in KERNELS:
            try:
                return KERNELS[name](g, **p)
            except Unsupported as e:
                if not g.native:
                    raise Unsupported(f"{name} : {e}") from e
        if not g.native:
            raise Unsupported(name)
        outs = tuple(g.name(f"{name}_{o}") for o in CATALOG[name].outputs)
        g.blocks.append(_native(name, p, outs))
        return outs
    outs = g.once(("indicator", name, tuple(p.items())), make)
    return outs[int(x.get("out", 0))], int(x.get("lag", 0))


def _native(name, p, outs):
    from .core import Block
    said = ", ".join(f"{k} {v:g}" for k, v in p.items())
    return Block(f"{name}{' (' + said + ')' if said else ''}", list(outs), [], (name, p, outs))


def at(x: tuple[str, int], more: int = 0) -> str:
    k = x[1] + more
    return x[0] if not k or x[0][0].isdigit() or x[0][0] == "-" else f"{x[0]}[{k}]"


def text(x) -> str:
    if isinstance(x, (int, float)):
        return f"{x:g}"
    if isinstance(x, str):
        return x
    p = ", ".join(f"{v:g}" for v in settings(x["ind"], x.get("p")).values())
    o = CATALOG[x["ind"]].outputs
    return x["ind"] + (f"({p})" if p else "") + (f".{o[int(x.get('out', 0))]}" if len(o) > 1 else "") + (f"[{x['lag']}]" if x.get("lag") else "")


def said(c: dict) -> str:
    k = int(c.get("within") or 1)
    return f"{text(c['a'])} {c['op']} {text(c['b'])}" + (f" (within {k})" if k > 1 else "")


def condition(g: Graph, c: dict) -> str:
    a, b, op = operand(g, c["a"]), operand(g, c["b"]), c["op"]
    key = ("condition", a, b, op, int(c.get("within") or 1))

    def known(*xs):
        return [f"ok({x})" for x in xs if not (x[0].isdigit() or x[0] == "-") and x not in PRICES]

    def make():
        sign, back = {">": (">", ""), "<": ("<", ""), "cross_up": (">", "<="), "cross_down": ("<", ">=")}[op]
        parts = [*known(at(a), at(b)), f"{at(a)} {sign} {at(b)}"]
        if back:
            parts += [*known(at(a, 1), at(b, 1)), f"{at(a, 1)} {back} {at(b, 1)}"]
        hit = g.block(said({**c, "within": 1}), ("hit",), f"$hit = 1 if {' and '.join(dict.fromkeys(parts))} else 0")[0]
        k = key[-1]
        if k == 1:
            return hit
        return g.block(said(c), ("recent",), f"""
            $recent = 0
            for j in range({k}):
                if ok({hit}[j]):
                    if {hit}[j] > 0:
                        $recent = 1
        """)[0]
    return g.once(key, make)


def plan(spec: dict, minutes: int, native: bool = False) -> tuple[Graph, dict]:
    """The graph, and the names of its results: target (1, -1, 0, or 2 and -2 on a new signal), stop, goal."""
    validate(spec)
    g = Graph(minutes, native)
    missing = []
    for side in SIDES:  # every item a target cannot say is named at once
        for c in spec.get(side) or []:
            for x in (c["a"], c["b"]):
                try:
                    operand(g, x)
                except Unsupported as e:
                    missing.append(str(e))
    if missing:
        raise Unsupported(", ".join(dict.fromkeys(missing)))
    sides = {}
    for side in SIDES:
        hits = [condition(g, c) for c in spec.get(side) or []]
        sides[side] = g.block({"long": "Long entry", "short": "Short entry", "exit_long": "Long exit", "exit_short": "Short exit"}[side], (side.replace("_", ""),),
                              f"${side.replace('_', '')} = " + (f"1 if {' and '.join(f'{h} > 0' for h in hits)} else 0" if hits else "0"))[0]
    lg, sh, xl, xs = (sides[s] for s in SIDES)
    now, held, target = g.block("Wanted position: 1 long, -1 short, 0 flat. 2 or -2 on the bar where the entry signal has just appeared", ("now", "held", "target"), f"""
        s: float = $held[1] if ok($held[1]) else 0
        before: float = $now[1] if ok($now[1]) else 0
        if s > 0 and {xl} > 0 or s < 0 and {xs} > 0:
            s = 0
        $now = 1 if {lg} > 0 and {sh} == 0 else (-1 if {sh} > 0 and {lg} == 0 else 0)
        if $now != 0:
            s = $now
        $held = s
        $target = 2 * s if $now != 0 and $now != before else s
    """)
    out = {"target": target, "atr": None}
    if float(spec.get("sl_atr", 0)) or float(spec.get("tp_atr", 0)):
        n = int(spec.get("atr", 14))
        out["atr"] = KERNELS["ATR"](g, timeperiod=n)[0]
    return g, out


def check_settings(spec: dict) -> None:
    """The settings the indicators themselves refuse, found on a few invented bars."""
    from ..connectors import demo
    from ..strategy import signals
    signals(spec, Cache(demo("EXPORT", "1h", 400)))
