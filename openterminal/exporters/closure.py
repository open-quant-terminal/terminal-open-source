"""Copies a function of the terminal, with everything it needs, into a file that stands alone.

The code is taken from the source, not rewritten: the exported indicator is the one the backtest used. TA-Lib calls go to shim.py.
"""
from __future__ import annotations

import ast
import builtins
import functools
import inspect
import sys
import textwrap
import types

import numpy as np

from . import shim

HOME = __name__.split(".")[0]


@functools.lru_cache(maxsize=64)
def _source(module: str) -> tuple[str, ast.Module]:
    text = inspect.getsource(sys.modules[module])
    return text, ast.parse(text)


def _codes(code):
    yield code
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from _codes(c)


def _node(fn):
    """The definition of a function in its module: a def by its name and line, a lambda by the place of its instructions."""
    text, tree = _source(fn.__module__)
    code = fn.__code__
    if fn.__name__ != "<lambda>":
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == code.co_name and code.co_firstlineno in (n.lineno, *(d.lineno for d in n.decorator_list)):
                return text, n
    spots = [p for p in code.co_positions() if p[0] and p[2] is not None and p[3] and (p[0], p[2]) != (p[1], p[3])]
    a, b = min((p[0], p[2]) for p in spots), max((p[1], p[3]) for p in spots)
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda) and (n.lineno, n.col_offset) <= a and (n.end_lineno, n.end_col_offset) >= b and n.lineno == code.co_firstlineno]
    if not found:
        raise ValueError(f"source introuvable : {fn}")
    return text, min(found, key=lambda n: (n.end_lineno - n.lineno, n.end_col_offset - n.col_offset))


class Copier:
    def __init__(self):
        self.lines: list[str] = []
        self.names: dict[str, object] = {}     # name in the file -> object
        self.known: dict[int, str] = {}        # id of the object -> its name
        self.keep: list = []                   # objects stay alive, so that an id stays theirs
        self.imports: set[str] = set()
        self.parts: dict[str, set] = {}        # talib or a module of ours -> functions used

    def free(self, name: str) -> str:
        k, new = 1, name
        while new in self.names:
            k += 1
            new = f"{name}_{k}"
        self.names[new] = None
        return new

    def _needs(self, node, codes, space) -> list[str]:
        """Global names really read by the code."""
        said = {n for c in codes for n in c.co_names}
        read = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        defaults = {n.id for f in ast.walk(node) if isinstance(f, ast.arguments) for d in (*f.defaults, *f.kw_defaults) if d for n in ast.walk(d) if isinstance(n, ast.Name)}
        return sorted((read & (said | defaults)) & set(space))

    def _bind(self, node, names, space, module) -> dict[str, str]:
        """Makes each global name available; returns those that had to change name."""
        moved = {}
        for x in names:
            got = self.give(space[x], x, node, module)
            if got != x:
                moved[x] = got
        return moved

    def give(self, v, hint: str, node=None, module: str = "") -> str:
        """Puts an object in the file and returns its name."""
        if isinstance(v, types.ModuleType):
            return self._module(v, hint, node)
        if id(v) in self.known and not isinstance(v, (int, float, str, bool, type(None))):
            return self.known[id(v)]
        fn = getattr(v, "py_func", v)
        if isinstance(fn, functools.partial):
            name = self.free(hint)
            inner = self.value(fn.func, hint + "_fn")
            self.lines.append(f"{name} = functools.partial({', '.join([inner, *(self.value(a, hint) for a in fn.args), *(f'{k}={self.value(a, hint)}' for k, a in fn.keywords.items())])})")
            self.imports.add("import functools")
            return self._keep(v, name)
        if isinstance(fn, types.FunctionType) and fn.__module__.split(".")[0] == HOME:
            return self._function(v, fn, hint)
        if isinstance(v, type) and v.__module__.split(".")[0] == HOME:
            return self._class(v)
        if callable(v) or isinstance(v, type):
            return self._outside(v, hint, module)
        if hint in self.names and self.names[hint] is not None and _same(self.names[hint], v):
            return hint
        name = self.free(hint)
        self.names[name] = v
        self.lines.append(f"{name} = {self.value(v, hint, node)}")
        return self._keep(v, name)

    def _keep(self, v, name):
        self.known[id(v)] = name
        self.keep.append(v)
        return name

    def _outside(self, v, hint, module) -> str:
        """Something of numpy, pandas or the standard library, under the name it has in its module."""
        if hasattr(builtins, getattr(v, "__name__", "")) and getattr(builtins, v.__name__) is v:
            return v.__name__
        for n in _source(module)[1].body if module else ():
            if isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == hint for a in n.names) and n.module and not n.level:
                a = next(a for a in n.names if (a.asname or a.name) == hint)
                self.imports.add(f"from {n.module} import {a.name}" + (f" as {a.asname}" if a.asname else ""))
                self.names.setdefault(hint, v)
                return self._keep(v, hint)
        top = v.__module__.split(".")[0]
        short = {"pandas": "pd", "numpy": "np"}.get(top)
        if not short:
            raise ValueError(f"dépendance non prévue : {v}")
        name = self.free(hint)
        self.lines.append(f"{name} = {short}.{v.__name__}")
        return self._keep(v, name)

    def _module(self, v, hint, node) -> str:
        top = v.__name__.split(".")[0]
        if top not in (HOME, "talib"):
            if top not in ("numpy", "pandas", *sys.stdlib_module_names):
                raise ValueError(f"dépendance non prévue : {top}")
            self.imports.add(f"import {v.__name__}" + (f" as {hint}" if hint != v.__name__ else ""))
            self.names.setdefault(hint, v)
            return hint
        used = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == hint}
        name = "talib" if top == "talib" else v.__name__.split(".")[-1]
        if name not in self.parts:
            self.parts[name] = set()
            self.names[name] = v
            self.imports.add("import types")
            self.lines.append(f"{name} = types.SimpleNamespace()" + ("  # the few functions of TA-Lib needed here, written again below" if top == "talib" else ""))
        for a in sorted(used - self.parts[name]):
            self.parts[name].add(a)
            if top == "talib" and not hasattr(shim, a):
                raise ValueError(f"talib.{a}")
            self.lines.append(f"{name}.{a} = {self.value(getattr(shim if top == 'talib' else v, a), a, node)}")
        return name

    def _function(self, v, fn, hint) -> str:
        text, node = _node(fn)
        plain = fn.__name__ != "<lambda>" and not fn.__code__.co_freevars
        name = self.free(fn.__name__ if fn.__name__ != "<lambda>" else hint if hint.isidentifier() else "f")
        self.names[name] = v
        self._keep(v, name)
        code = textwrap.dedent(" " * node.col_offset + ast.get_source_segment(text, node))
        moved = self._bind(node, self._needs(node, _codes(fn.__code__), fn.__globals__), fn.__globals__, fn.__module__)
        cells = {k: c.cell_contents for k, c in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True)}
        cells = {k: self.value(c, k, node) for k, c in cells.items() if c is not v and c is not fn}
        speed = "@njit\n" if hasattr(v, "py_func") else ""
        if speed:
            self.names.setdefault("njit", None)
        if fn.__name__ == "<lambda>":
            code = f"return {code}" if "\n" not in code else f"return ({code})"
        else:
            code = speed + code + (f"\nreturn {fn.__name__}" if not plain or moved or name != fn.__name__ else "")
        if code.startswith(("def", "@")) and "\nreturn " not in code[-len(fn.__name__) - 9:]:
            self.lines.append(code)
            return name
        given = {**moved, **{k: c for k, c in cells.items()}}
        self.lines.append(f"def _make_{name}({', '.join(given)}):\n{textwrap.indent(code, '    ')}\n\n\n{name} = _make_{name}({', '.join(given.values())})")
        return name

    def _class(self, v) -> str:
        text, tree = _source(v.__module__)
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == v.__name__)
        name = self.free(v.__name__)
        if name != v.__name__:
            raise ValueError(f"deux classes {v.__name__}")
        self._keep(v, name)
        space = vars(sys.modules[v.__module__])
        methods = [getattr(getattr(x, "fget", x), "__code__", None) for x in vars(v).values()]
        moved = self._bind(node, self._needs(node, [c for m in methods if m for c in _codes(m)], space), space, v.__module__)
        if moved:
            raise ValueError(f"noms en double dans {name}")
        self.lines.append(ast.get_source_segment(text, node))
        return name

    def value(self, v, hint, node=None) -> str:
        """How to write a value."""
        if v is None or isinstance(v, (bool, int, str)):
            return repr(v)
        if isinstance(v, float):
            return repr(v) if np.isfinite(v) else f'float("{v}")'
        if isinstance(v, np.generic):
            return self.value(v.item(), hint)
        if isinstance(v, (tuple, list)):
            inside = ", ".join(self.value(x, hint, node) for x in v)
            return f"({inside}{',' if len(v) == 1 else ''})" if isinstance(v, tuple) else f"[{inside}]"
        if isinstance(v, (set, frozenset)):
            return "{" + ", ".join(sorted(self.value(x, hint) for x in v)) + "}" if v else "set()"
        if isinstance(v, dict):
            asked = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant)} if node is not None and len(v) > 30 else None  # a whole catalogue: only what is read
            return "{" + ", ".join(f"{self.value(k, hint)}: {self.value(x, k if isinstance(k, str) else hint, node)}" for k, x in v.items() if asked is None or k in asked) + "}"
        if isinstance(v, np.ndarray):
            self.imports.add("import numpy as np")
            return f"np.array({v.tolist()!r})"
        if isinstance(v, range):
            return repr(v)
        if type(v).__name__ == "ZoneInfo":
            self.imports.add("from zoneinfo import ZoneInfo")
            return f"ZoneInfo({v.key!r})"
        if type(v).__module__.split(".")[0] == "statistics":
            self.imports.add("from statistics import NormalDist")
            return repr(v)
        if callable(v):
            return self.give(v, hint, node, getattr(getattr(v, "py_func", v), "__module__", "") if getattr(getattr(v, "py_func", v), "__module__", "").startswith(HOME) else "")
        raise ValueError(f"valeur non prévue : {type(v).__name__}")


def _same(a, b):
    try:
        return type(a) is type(b) and bool(a == b)
    except ValueError:
        return False
