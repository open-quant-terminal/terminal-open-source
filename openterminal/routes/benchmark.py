"""Compare a backtest with a benchmark."""
from fastapi import APIRouter
from pydantic import Field

from .. import benchmark
from ..api import Period, Reply, cache_for

router = APIRouter()


class Against(Period):
    against: str = Field("", max_length=200)


@router.get("/api/benchmark/indices")
def indices():
    return [{"id": f"index:{k}", "name": v} for k, v in benchmark.INDICES.items()]


@router.post("/api/benchmark")
def do_benchmark(q: Against):
    day = lambda d: d.isoformat() if d else None  # noqa: E731
    other = cache_for(q.against) if q.against and not q.against.startswith("index:") else None
    return Reply(benchmark.compare(q.spec, cache_for(q.dataset, q.spec), q.against, other, **q.money.split(q.dataset), start=day(q.start), end=day(q.end), unseen=q.unseen, reveal=q.reveal))
