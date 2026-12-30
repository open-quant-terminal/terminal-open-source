"""Extra API routes, one file per feature. Each file exposes `router`; a file that is present is served."""
from __future__ import annotations

import importlib
import pkgutil

ALL = [importlib.import_module(f"{__name__}.{m.name}").router for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)]
