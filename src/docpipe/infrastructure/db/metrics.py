"""Operational metrics computed from the tables. Nothing is stored: every call counts again."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    ColumnElement,
    Connection,
    Float,
    case,
    func,
    select,
)

from docpipe.domain.enums import JobStatus, Stage
from docpipe.domain.metrics import ModelMetrics, OpsMetrics, StageMetrics, TokenMetrics
from docpipe.infrastructure.db import tables as t


def _count_if(condition: ColumnElement[bool]) -> ColumnElement[int]:
    return func.coalesce(func.sum(case((condition, 1), else_=0)), 0)


def _seconds(interval: ColumnElement[Any]) -> ColumnElement[float]:
    return func.extract("epoch", interval).cast(Float)


def _stage(conn: Connection, stage: Stage, now: datetime) -> StageMetrics:
    jobs = t.jobs.c
    pending = jobs.status == JobStatus.PENDING.value
    succeeded = jobs.status == JobStatus.SUCCEEDED.value
    row = conn.execute(
        select(
            _count_if(pending).label("pending_jobs"),
            func.min(case((pending, jobs.created_at))).label("oldest_pending"),
            _count_if(jobs.status == JobStatus.RUNNING.value).label("running_jobs"),
            _count_if(jobs.status == JobStatus.FAILED.value).label("failed_jobs"),
            _count_if(jobs.attempts > 1).label("retried_jobs"),
            func.avg(case((succeeded, _seconds(jobs.ended_at - jobs.started_at)))).label(
                "avg_duration_seconds"
            ),
            func.avg(_seconds(jobs.started_at - jobs.created_at)).label("avg_queue_wait_seconds"),
        ).where(jobs.stage == stage.value)
    ).one()
    values = row._asdict()
    oldest = values.pop("oldest_pending")
    return StageMetrics(
        oldest_pending_seconds=(now - oldest).total_seconds() if oldest else None, **values
    )


def _counts(conn: Connection, column: Column[object]) -> dict[str, int]:
    """How many tokens of current runs have each value of a column."""
    current = t.tokens.join(t.documents, t.documents.c.current_run_id == t.tokens.c.run_id)
    query = select(column, func.count()).select_from(current).group_by(column).order_by(column)
    return {str(value): count for value, count in conn.execute(query)}


def _models(conn: Connection) -> dict[str, ModelMetrics]:
    calls = t.llm_calls.c
    totals = conn.execute(
        select(
            calls.model,
            func.count().label("calls"),
            func.percentile_cont(0.5).within_group(calls.latency_ms).label("p50_latency_ms"),
            func.percentile_cont(0.95).within_group(calls.latency_ms).label("p95_latency_ms"),
            func.sum(calls.input_tokens).cast(BigInteger).label("input_tokens"),
            func.sum(calls.output_tokens).cast(BigInteger).label("output_tokens"),
        )
        .group_by(calls.model)
        .order_by(calls.model)
    ).all()
    outcomes: dict[str, dict[str, int]] = {}
    grouped = select(calls.model, calls.outcome, func.count()).group_by(calls.model, calls.outcome)
    for model, outcome, count in conn.execute(grouped.order_by(calls.model, calls.outcome)):
        outcomes.setdefault(model, {})[outcome] = count
    return {row.model: _model(row._asdict(), outcomes[row.model]) for row in totals}


def _model(values: dict[str, object], by_outcome: dict[str, int]) -> ModelMetrics:
    values.pop("model")
    return ModelMetrics.model_validate({**values, "by_outcome": by_outcome})


def read_metrics(conn: Connection, now: datetime) -> OpsMetrics:
    return OpsMetrics(
        stages={stage.value: _stage(conn, stage, now) for stage in Stage},
        tokens=TokenMetrics(
            by_status=_counts(conn, t.tokens.c.status),
            by_tier=_counts(conn, t.tokens.c.tier),
            by_band=_counts(conn, t.tokens.c.nlp_confidence),
        ),
        llm=_models(conn),
    )
