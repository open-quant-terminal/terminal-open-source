"""Export of a strategy to another platform, and comparison of both lists of trades."""
from __future__ import annotations

from fastapi import APIRouter, Form, UploadFile

from .. import data, exporters
from ..api import MAX_UPLOAD, Reply, Test, cache_for
from ..exporters import compare
from ..strategy import run

router = APIRouter()


def minutes_of(df) -> int:
    """Bar length, read on the bars: the most frequent gap."""
    gap = df["timestamp"].diff().mode()
    return int(gap.iloc[0].total_seconds() // 60) if len(gap) else 0


class Export(Test):
    target: str = "python"
    lang: str = "fr"
    check: bool = True


@router.get("/api/export/targets")
def targets():
    return Reply(exporters.coverage())


@router.post("/api/export")
def do_export(q: Export):
    """Code, warnings, and the proof: the same calculations run on the last bars, trade by trade against the engine."""
    cache = cache_for(q.dataset, q.spec)
    m, money = minutes_of(cache.df), q.money.split(q.dataset)
    out = exporters.export(q.spec, q.target, m, (data.source(q.dataset) or {}).get("symbol") or q.dataset, **money, lang=q.lang)
    if q.check:
        c = exporters.check(q.spec, cache.df, m, **money)
        ok = c["same"] == c["trades"] == c["exported"]
        c["text"] = (f"Calculs de l'export rejoués sur {c['bars']} barres : {c['same']} trades identiques sur {c['trades']}."
                     + ("" if ok else " Ils ne sont pas tous identiques : n'utilise pas cet export sans vérifier les écarts.")
                     + (" Moins de 30 trades : la vérification est faible." if ok and c["trades"] < 30 else "")
                     + ("" if q.target == "python" else " La plateforme elle-même n'a pas été testée ici."))
        out["check"] = {**c, "ok": ok}
    return Reply(out)


def _trades(q: Test):
    cache, money = cache_for(q.dataset, q.spec), q.money.split(q.dataset)
    return cache.df, compare.ours(run(q.spec, cache, **money), money["costs"]), money["costs"]


@router.post("/api/export/trades")
def trades_sheet(q: Test):
    """Our list of trades as CSV, times in UTC."""
    _, rows, _ = _trades(q)
    return Reply({"file": "trades.csv", "count": len(rows), "csv": compare.sheet(rows)})


@router.post("/api/export/compare")
def compare_sheet(file: UploadFile, test: str = Form(max_length=200_000)):
    """file: the list of trades of the platform. test: the same JSON as /api/backtest."""
    raw = file.file.read(MAX_UPLOAD // 10 + 1)
    if len(raw) > MAX_UPLOAD // 10:
        raise ValueError("Fichier trop lourd : 20 Mo au plus. Exporte une période plus courte.")
    df, rows, costs = _trades(Test.model_validate_json(test))
    return Reply(compare.compare(rows, raw, minutes_of(df), costs))
