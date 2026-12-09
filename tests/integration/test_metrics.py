"""Operational metrics: queue depth, stage timings, token counts and LLM usage."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import Connection, Engine, insert, select

from docpipe.infrastructure.db import tables as t
from docpipe.infrastructure.db.metrics import read_metrics
from docpipe.infrastructure.db.uow import SqlUnitOfWork

NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)


def ago(seconds: float) -> datetime:
    return NOW - timedelta(seconds=seconds)


def add_run(conn: Connection, name: str) -> UUID:
    conn.execute(insert(t.documents).values(id=name, created_at=ago(600)))
    run_id: UUID = conn.execute(
        insert(t.runs)
        .values(
            document_id=name, run_number=1, source_text="x", text_sha256="0" * 64, size_bytes=1,
            status="classifying", ruleset_version=1, ladder_version=1, created_at=ago(600),
        )
        .returning(t.runs.c.id)
    ).scalar_one()  # fmt: skip
    conn.execute(t.documents.update().where(t.documents.c.id == name).values(current_run_id=run_id))
    return run_id


def add_job(conn: Connection, run_id: UUID, stage: str, status: str, **values: object) -> UUID:
    statement = insert(t.jobs).values(run_id=run_id, stage=stage, status=status, **values)
    job_id: UUID = conn.execute(statement.returning(t.jobs.c.id)).scalar_one()
    return job_id


def add_token(conn: Connection, run_id: UUID, position: int, **values: object) -> None:
    fields: dict[str, object] = {
        "run_id": run_id, "text": "x", "nlp_entity_type": "ORG", "char_start": position,
        "char_end": position + 1, "page_number": 1, "sentence_number": 1,
        "nlp_confidence": "low", "status": "pending", "tier": 1,
    }  # fmt: skip
    conn.execute(insert(t.tokens).values(**{**fields, **values}))


def add_call(conn: Connection, job_id: UUID, model: str, latency: int, outcome: str = "ok") -> None:
    prompt_id = conn.execute(select(t.prompts.c.id).limit(1)).scalar_one()
    conn.execute(
        insert(t.llm_calls).values(
            job_id=job_id, tier=1, provider="stub", model=model, prompt_id=prompt_id,
            input_tokens=100, output_tokens=10, latency_ms=latency, outcome=outcome,
            created_at=ago(10),
        )
    )  # fmt: skip


def test_an_empty_database_gives_zeros_and_nulls(clean_db: Engine) -> None:
    with clean_db.connect() as conn:
        metrics = read_metrics(conn, NOW)
    assert set(metrics.stages) == {"extraction", "classification"}
    for stage in metrics.stages.values():
        assert (stage.pending_jobs, stage.running_jobs, stage.failed_jobs, stage.retried_jobs) == (
            0, 0, 0, 0,
        )  # fmt: skip
        assert stage.oldest_pending_seconds is None
        assert stage.avg_duration_seconds is None and stage.avg_queue_wait_seconds is None
    assert metrics.tokens.by_status == {} and metrics.tokens.by_tier == {}
    assert metrics.tokens.by_band == {} and metrics.llm == {}


def test_every_number_is_computed_from_the_rows(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        conn = tx.connection
        first, second, third = (add_run(conn, name) for name in ("a", "b", "c"))
        add_job(conn, first, "extraction", "succeeded", attempts=1,
                created_at=ago(100), started_at=ago(90), ended_at=ago(86))  # fmt: skip
        add_job(conn, second, "extraction", "succeeded", attempts=3,
                created_at=ago(80), started_at=ago(60), ended_at=ago(52))  # fmt: skip
        add_job(conn, third, "extraction", "pending", created_at=ago(45))
        running = add_job(conn, first, "classification", "running", attempts=2,
                          created_at=ago(86), started_at=ago(80))  # fmt: skip
        add_job(conn, second, "classification", "failed", attempts=5, last_error="boom",
                created_at=ago(52), started_at=ago(50), ended_at=ago(40))  # fmt: skip
        add_job(conn, third, "classification", "pending", created_at=ago(30))
        add_token(conn, first, 0, status="classified", tier=0, nlp_confidence="high",
                  classification="DATE")  # fmt: skip
        add_token(conn, first, 2, status="classified", tier=1, classification="COMPANY")
        add_token(conn, first, 4, status="needs_review", tier=3, nlp_confidence="review",
                  classification="UNKNOWN")  # fmt: skip
        add_token(conn, second, 0)
        for latency in (100, 200, 300, 400):
            add_call(conn, running, "model-a", latency)
        add_call(conn, running, "model-a", 1000, outcome="timeout")
        add_call(conn, running, "model-b", 50)
        metrics = read_metrics(conn, NOW)

    extraction, classification = metrics.stages["extraction"], metrics.stages["classification"]
    assert (extraction.pending_jobs, extraction.oldest_pending_seconds) == (1, 45.0)
    assert (extraction.running_jobs, extraction.failed_jobs, extraction.retried_jobs) == (0, 0, 1)
    assert extraction.avg_duration_seconds == 6.0, "(4 + 8) / 2 over finished jobs"
    assert extraction.avg_queue_wait_seconds == 15.0, "(10 + 20) / 2 over started jobs"
    assert (classification.pending_jobs, classification.oldest_pending_seconds) == (1, 30.0)
    assert (classification.running_jobs, classification.failed_jobs) == (1, 1)
    assert classification.retried_jobs == 2
    assert classification.avg_duration_seconds is None, "only succeeded jobs have a duration"
    assert classification.avg_queue_wait_seconds == 4.0, "(6 + 2) / 2"
    assert metrics.tokens.by_status == {"classified": 2, "needs_review": 1, "pending": 1}
    assert metrics.tokens.by_tier == {"0": 1, "1": 2, "3": 1}
    assert metrics.tokens.by_band == {"high": 1, "low": 2, "review": 1}
    model_a = metrics.llm["model-a"]
    assert (model_a.calls, model_a.by_outcome) == (5, {"ok": 4, "timeout": 1})
    assert (model_a.p50_latency_ms, model_a.p95_latency_ms) == pytest.approx((300.0, 880.0))
    assert (model_a.input_tokens, model_a.output_tokens) == (500, 50)
    assert metrics.llm["model-b"].calls == 1 and metrics.llm["model-b"].p95_latency_ms == 50.0


def test_tokens_of_superseded_runs_are_not_counted(seeded: SqlUnitOfWork) -> None:
    with seeded.begin() as tx:
        conn = tx.connection
        old = add_run(conn, "a")
        add_token(conn, old, 0)
        new: UUID = conn.execute(
            insert(t.runs)
            .values(
                document_id="a", run_number=2, source_text="y", text_sha256="1" * 64,
                size_bytes=1, status="pending", ruleset_version=1, ladder_version=1,
                created_at=ago(5),
            )
            .returning(t.runs.c.id)
        ).scalar_one()  # fmt: skip
        conn.execute(t.documents.update().values(current_run_id=new))
        assert read_metrics(conn, NOW).tokens.by_status == {}
