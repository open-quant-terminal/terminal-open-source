"""One small language for all the exports.

Each indicator is written once, in a subset of Python (see kernels.py), then printed in Python, Pine Script, MQL5 and C#.
The Python print is what the tests compare with the engine, bar by bar and trade by trade: the other prints come from the same tree.

The language: a series `x` is its value on the current bar, `x[k]` its value k bars before, missing when it does not exist.
`name: float = value` declares a local. Loops run on literal bounds. Missing values go through sums and products, and are never compared:
a kernel tests `ok(x)` first. The tests run a strict print that stops on any comparison with a missing value.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

PRICES = ("open", "high", "low", "close", "volume")
CLOCK = ("utc_day", "utc_minute", "ny_day", "ny_minute", "london_day", "london_minute", "berlin_day", "berlin_minute", "tokyo_day", "tokyo_minute", "utc_month")
FUNCS = {"ok", "abs", "max", "min", "sqrt", "log", "exp", "atan", "floor", "pow"}


class Unsupported(ValueError):
    """Asked for something a target cannot say exactly."""


@dataclass
class Block:
    title: str
    outs: list[str] = field(default_factory=list)
    code: list[str] = field(default_factory=list)
    native: tuple | None = None   # (indicator, parameters, outputs): computed by an embedded Python function instead


class Graph:
    """The program being written: blocks in order, each one filling its own series."""

    def __init__(self, minutes: int = 60, native: bool = False):
        self.minutes, self.native = minutes, native
        self.blocks: list[Block] = []
        self.inputs: list[tuple[str, float, str]] = []
        self._names: dict[str, int] = {}
        self._memo: dict = {}

    def name(self, hint: str) -> str:
        hint = re.sub(r"\W", "", hint).lower() or "x"
        k = self._names[hint] = self._names.get(hint, 0) + 1
        return f"{hint}_{k}"

    def once(self, key, make):
        """The same calculation is written once."""
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def block(self, title: str, outs: tuple[str, ...], code: str) -> tuple[str, ...]:
        """`code` names its own series $a, $b...; they receive unique names."""
        names = {o: self.name(o) for o in outs}
        text = re.sub(r"\$(\w+)", lambda m: names[m[1]], code)
        k = len(self.blocks) + 1
        tree = ast.parse(_dedent(text))
        local = {n.target.id for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)} | {n.target.id for n in ast.walk(tree) if isinstance(n, ast.For)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id in local:
                n.id = f"{n.id}_b{k}"
        self.blocks.append(Block(title, list(names.values()), [tree]))
        return tuple(names.values())

    def let(self, hint: str, expr: str, title: str = "") -> str:
        return self.once(("let", hint, expr), lambda: self.block(title, (hint,), f"${hint} = {expr}")[0])

    def input(self, name: str, value: float, label: str) -> str:
        self.inputs.append((name, value, label))
        return name

    def reach(self) -> int:
        """Longest look back, in bars."""
        far = 1
        for b in self.blocks:
            for tree in b.code:
                for n in ast.walk(tree):
                    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
                        far = max(far, int(n.slice.value))
                    if isinstance(n, ast.For):
                        far = max(far, int(ast.literal_eval(n.iter.args[-1])))
        return far + 1

    def used(self) -> set[str]:
        return {n.id for b in self.blocks for t in b.code for n in ast.walk(t) if isinstance(n, ast.Name)}


def _dedent(text: str) -> str:
    import textwrap
    return textwrap.dedent(text).strip()


LEVEL = {ast.Or: 1, ast.And: 2, ast.Not: 3, ast.Compare: 4, ast.Add: 5, ast.Sub: 5, ast.Mult: 6, ast.Div: 6, ast.Mod: 6, ast.USub: 7}
SIGN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def number(v) -> str:
    v = float(v)
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v)}.0"
    s = repr(v)
    return s if "e" not in s else f"{v:.20f}".rstrip("0")


class Printer:
    """Prints the tree in one language. The subclasses give the words."""

    indent = "   "
    words = {ast.And: "&&", ast.Or: "||", ast.Not: "!"}
    funcs: dict[str, str] = {}
    comment = "//"
    nan = "na"

    def __init__(self, g: Graph):
        self.g = g
        self.series = {o for b in g.blocks for o in b.outs} | set(PRICES) | set(CLOCK)

    # -- expressions

    def expr(self, n, level=0) -> str:
        if isinstance(n, ast.Constant):
            return number(n.value)
        if isinstance(n, ast.Name):
            return self.nan if n.id == "nan" else self.now(n.id) if n.id in self.series else self.local(n.id)
        if isinstance(n, ast.Subscript):
            return self.ago(n.value.id, self.whole(n.slice))
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                return self.wrap(f"{self.words[ast.Not]}{' ' if self.words[ast.Not].isalpha() else ''}{self.expr(n.operand, 8 if self.words[ast.Not] == '!' else 3)}", 3, level)
            return self.wrap(f"-{self.expr(n.operand, 7)}", 7, level)
        if isinstance(n, ast.BinOp):
            k = LEVEL[type(n.op)]
            return self.wrap(f"{self.expr(n.left, k)} {SIGN[type(n.op)]} {self.expr(n.right, k + 1)}", k, level)
        if isinstance(n, ast.BoolOp):
            k = LEVEL[type(n.op)]
            return self.wrap(f" {self.words[type(n.op)]} ".join(self.expr(v, k + 1) for v in n.values), k, level)
        if isinstance(n, ast.Compare):
            return self.wrap(f"{self.side(n.left)} {SIGN[type(n.ops[0])]} {self.side(n.comparators[0])}", 4, level)
        if isinstance(n, ast.IfExp):
            return "(" + self.choose(self.expr(n.test, 1), self.expr(n.body, 1), self.expr(n.orelse, 1)) + ")"
        if isinstance(n, ast.Call):
            return self.call(n.func.id, [self.expr(a) for a in n.args])
        raise Unsupported(ast.dump(n))

    def side(self, n) -> str:
        return self.expr(n, 5)

    @staticmethod
    def wrap(s, k, level):
        return f"({s})" if k < level else s

    def whole(self, n) -> str:
        """An index: whole numbers only."""
        if isinstance(n, ast.Constant):
            return str(int(n.value))
        if isinstance(n, ast.Name):
            return n.id
        return f"{self.whole(n.left)} {SIGN[type(n.op)]} {self.whole(n.right)}"

    def local(self, x):
        return x

    def choose(self, c, a, b):
        return f"{c} ? {a} : {b}"

    def call(self, name, args):
        return f"{self.funcs[name]}({', '.join(args)})"

    # -- statements

    def body(self, nodes, depth) -> list[str]:
        out = []
        for n in nodes:
            pad = self.indent * depth
            if isinstance(n, ast.AnnAssign):
                out.append(pad + self.declare(n.annotation.id, n.target.id, self.expr(n.value) if n.annotation.id == "float" else self.whole(n.value)))
            elif isinstance(n, ast.Assign):
                t = n.targets[0].id
                out.append(pad + (self.put(t, self.expr(n.value)) if t in self.series else self.set(t, self.expr(n.value))))
            elif isinstance(n, ast.AugAssign):
                t = n.target.id
                out.append(pad + self.set(t, f"{t} {SIGN[type(n.op)]} {self.expr(n.value, LEVEL[type(n.op)] + 1)}"))
            elif isinstance(n, ast.If):
                out += self.when(n, depth)
            elif isinstance(n, ast.For):
                a = [int(ast.literal_eval(x)) for x in n.iter.args]
                a, b = (0, a[0]) if len(a) == 1 else a
                if a < b:
                    out += self.loop(n.target.id, a, b, self.body(n.body, depth + 1), pad)
            elif isinstance(n, ast.Break):
                out.append(pad + self.end("break"))
            else:
                raise Unsupported(ast.dump(n))
        return out

    def end(self, s):
        return s + ";"

    def when(self, n, depth, word="if"):
        pad = self.indent * depth
        out = [f"{pad}{word} ({self.expr(n.test)})", f"{pad}{{", *self.body(n.body, depth + 1), f"{pad}}}"]
        if len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            return out + self.when(n.orelse[0], depth, "else if")
        return out + ([f"{pad}else", f"{pad}{{", *self.body(n.orelse, depth + 1), f"{pad}}}"] if n.orelse else [])

    def loop(self, j, a, b, body, pad):
        return [f"{pad}for (int {j} = {a}; {j} < {b}; {j}++)", f"{pad}{{", *body, f"{pad}}}"]

    def declare(self, kind, x, v):
        return f"{'double' if kind == 'float' else 'int'} {x} = {v};"

    def set(self, x, v):
        return f"{x} = {v};"

    def put(self, x, v):
        return f"{self.now(x)} = {v};"

    def blocks(self, depth=0) -> list[str]:
        out = []
        for b in self.g.blocks:
            out += ([f"{self.indent * depth}{self.comment} {b.title}"] if b.title else []) + self.body(b.code[0].body, depth)
        return out


class PythonPrinter(Printer):
    indent = "    "
    words = {ast.And: "and", ast.Or: "or", ast.Not: "not"}
    funcs = {"abs": "abs", "max": "max", "min": "min", "sqrt": "math.sqrt", "log": "math.log", "exp": "math.exp", "atan": "math.atan", "floor": "math.floor", "pow": "pow"}
    comment, nan = "#", "nan"

    def __init__(self, g, strict=False):
        super().__init__(g)
        self.strict = strict

    def now(self, x):
        return f"{x}[i]"

    def ago(self, x, k):
        return self.now(x) if k == "0" else f"({x}[i - {k}] if i >= {k} else nan)" if re.fullmatch(r"\w+", k) else f"({x}[i - ({k})] if i >= {k} else nan)"

    def side(self, n):
        s = self.expr(n, 5)
        return f"sure({s})" if self.strict and not isinstance(n, ast.Constant) else s

    def choose(self, c, a, b):
        return f"{a} if {c} else {b}"

    def call(self, name, args):
        return f"({args[0]} == {args[0]})" if name == "ok" else super().call(name, args)

    def end(self, s):
        return s

    def declare(self, kind, x, v):
        return f"{x} = {v}"

    def set(self, x, v):
        return f"{x} = {v}"

    put = lambda self, x, v: f"{x}[i] = {v}"  # noqa: E731

    def when(self, n, depth, word="if"):
        pad = self.indent * depth
        out = [f"{pad}{word} {self.expr(n.test)}:", *self.body(n.body, depth + 1)]
        if len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            return out + self.when(n.orelse[0], depth, "elif")
        return out + ([f"{pad}else:", *self.body(n.orelse, depth + 1)] if n.orelse else [])

    def loop(self, j, a, b, body, pad):
        return [f"{pad}for {j} in range({a}, {b}):" if a else f"{pad}for {j} in range({b}):", *body]


class PinePrinter(Printer):
    indent = "    "
    words = {ast.And: "and", ast.Or: "or", ast.Not: "not"}
    funcs = {k: f"math.{k}" for k in FUNCS - {"ok"}}

    def now(self, x):
        return x

    def ago(self, x, k):
        return x if k == "0" else f"{x}[{k}]"

    def call(self, name, args):
        return f"(not na({args[0]}))" if name == "ok" else super().call(name, args)

    def end(self, s):
        return s

    def declare(self, kind, x, v):
        return f"{kind} {x} = {v}"

    def set(self, x, v):
        return f"{x} := {v}"

    put = set

    def when(self, n, depth, word="if"):
        pad = self.indent * depth
        out = [f"{pad}{word} {self.expr(n.test)}", *self.body(n.body, depth + 1)]
        if len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            return out + self.when(n.orelse[0], depth, "else if")
        return out + ([f"{pad}else", *self.body(n.orelse, depth + 1)] if n.orelse else [])

    def loop(self, j, a, b, body, pad):
        return [f"{pad}for {j} = {a} to {b - 1}", *body]

    def blocks(self, depth=0):
        out = []
        for b in self.g.blocks:
            out += [f"// {b.title}"] if b.title else []
            nodes = b.code[0].body
            if len(nodes) == 1 and isinstance(nodes[0], ast.Assign) and nodes[0].targets[0].id in b.outs:  # a single line
                out.append(f"float {nodes[0].targets[0].id} = {self.expr(nodes[0].value)}")
            else:
                out += [f"float {o} = na" for o in b.outs] + self.body(nodes, 0)
        return out


class MqlPrinter(Printer):
    funcs = {"ok": "MathIsValidNumber", "abs": "MathAbs", "max": "MathMax", "min": "MathMin", "sqrt": "MathSqrt", "log": "MathLog", "exp": "MathExp", "atan": "MathArctan",
             "floor": "MathFloor", "pow": "MathPow"}
    nan = "NOTHING"

    def now(self, x):
        return f"b_{x}[i]" if x in PRICES or x in CLOCK else f"{x}[i]"

    def ago(self, x, k):
        return self.now(x) if k == "0" else f"Ago({self.now(x)[:-3]}, i, {k})"


class SharpPrinter(MqlPrinter):
    indent = "    "
    funcs = {"abs": "Math.Abs", "max": "Math.Max", "min": "Math.Min", "sqrt": "Math.Sqrt", "log": "Math.Log", "exp": "Math.Exp", "atan": "Math.Atan", "floor": "Math.Floor",
             "pow": "Math.Pow"}
    nan = "double.NaN"

    def call(self, name, args):
        return f"!double.IsNaN({args[0]})" if name == "ok" else super().call(name, args)
