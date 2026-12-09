"""Operational metrics for whoever runs the pipeline. Counts and timings only, never text."""

from fastapi import APIRouter

from docpipe.domain.metrics import OpsMetrics
from docpipe.entrypoints.api.deps import Uow
from docpipe.infrastructure.db.metrics import read_metrics
from docpipe.infrastructure.system import SystemClock

router = APIRouter()


@router.get("/ops/metrics")
def metrics(uow: Uow) -> OpsMetrics:
    """Queue depth and waits per stage, token counts, and LLM usage per model."""
    with uow.begin() as tx:
        return read_metrics(tx.connection, SystemClock().now())
