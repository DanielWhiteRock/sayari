"""The metrics reader over varied data: each number against rows chosen to pin it down."""

from datetime import datetime, timedelta
from itertools import count
from uuid import UUID

import pytest
from sqlalchemy import Connection

from docpipe.domain.metrics import OpsMetrics, StageMetrics
from docpipe.infrastructure.db import tables as t
from docpipe.infrastructure.db.metrics import read_metrics
from tests.support.db import (
    NOW,
    add_document,
    add_job,
    add_llm_call,
    add_prompt,
    add_run,
    add_token,
)

numbers = count()


def ago(seconds: float) -> datetime:
    return NOW - timedelta(seconds=seconds)


def current_run(conn: Connection) -> UUID:
    """A new document whose current run is a new run."""
    document_id = add_document(conn, f"doc-{next(numbers)}")
    run_id = add_run(conn, document_id)
    conn.execute(
        t.documents.update().where(t.documents.c.id == document_id).values(current_run_id=run_id)
    )
    return run_id


def job(
    conn: Connection,
    status: str,
    stage: str = "extraction",
    created_at: float = 0,
    started_at: float | None = None,
    ended_at: float | None = None,
    attempts: int = 0,
) -> UUID:
    """A job of its own run. Times are given as seconds before NOW."""
    return add_job(
        conn,
        current_run(conn),
        stage,
        status=status,
        attempts=attempts,
        created_at=ago(created_at),
        started_at=None if started_at is None else ago(started_at),
        ended_at=None if ended_at is None else ago(ended_at),
    )


def stage_metrics(conn: Connection, stage: str = "extraction", now: datetime = NOW) -> StageMetrics:
    return read_metrics(conn, now).stages[stage]


def calls(conn: Connection, model: str, latencies: list[int], **values: object) -> None:
    job_id = job(conn, "running", "classification")
    prompt_id = add_prompt(conn, f"prompt-{next(numbers)}")
    for latency in latencies:
        add_llm_call(conn, job_id, prompt_id, model=model, latency_ms=latency, **values)


def test_queue_depth_counts_each_state_separately_for_each_stage(conn: Connection) -> None:
    extraction = ["pending"] * 3 + ["running"] * 2 + ["failed"] + ["succeeded"] * 4
    classification = ["pending"] + ["failed"] * 2 + ["cancelled"] * 5
    for status in extraction:
        job(conn, status, "extraction")
    for status in classification:
        job(conn, status, "classification")
    metrics = read_metrics(conn, NOW)
    first, second = metrics.stages["extraction"], metrics.stages["classification"]
    assert (first.pending_jobs, first.running_jobs, first.failed_jobs) == (3, 2, 1)
    assert (second.pending_jobs, second.running_jobs, second.failed_jobs) == (1, 0, 2)


def test_the_oldest_pending_age_is_that_of_the_longest_waiting_pending_job(
    conn: Connection,
) -> None:
    for waited in (12, 340.5, 45):
        job(conn, "pending", created_at=waited)
    job(conn, "running", created_at=9_000, started_at=8_000)
    job(conn, "failed", created_at=7_000)
    job(conn, "pending", "classification", created_at=20)
    assert stage_metrics(conn).oldest_pending_seconds == 340.5
    assert stage_metrics(conn, "classification").oldest_pending_seconds == 20.0


def test_the_oldest_pending_age_grows_with_the_clock_it_is_read_at(conn: Connection) -> None:
    job(conn, "pending", created_at=30)
    later = NOW + timedelta(minutes=10)
    assert stage_metrics(conn, now=later).oldest_pending_seconds == 630.0


def test_there_is_no_oldest_pending_age_when_nothing_is_waiting(conn: Connection) -> None:
    job(conn, "running", created_at=50, started_at=40)
    job(conn, "succeeded", created_at=50, started_at=40, ended_at=30)
    stage = stage_metrics(conn)
    assert (stage.pending_jobs, stage.oldest_pending_seconds) == (0, None)


@pytest.mark.parametrize(
    "attempts,expected",
    [([0, 1, 1], 0), ([2], 1), ([1, 2, 3, 7], 3), ([0, 0, 5], 1)],
)
def test_a_job_counts_as_retried_once_it_needed_more_than_one_attempt(
    conn: Connection, attempts: list[int], expected: int
) -> None:
    for status, number in zip(
        ["succeeded", "running", "failed", "pending"], attempts, strict=False
    ):
        job(conn, status, attempts=number)
    job(conn, "failed", "classification", attempts=9)
    assert stage_metrics(conn).retried_jobs == expected


def test_average_duration_covers_succeeded_jobs_only_and_keeps_fractions(
    conn: Connection,
) -> None:
    job(conn, "succeeded", created_at=100, started_at=90, ended_at=88.5)
    job(conn, "succeeded", created_at=100, started_at=60, ended_at=57)
    job(conn, "failed", created_at=100, started_at=90, ended_at=10)
    job(conn, "cancelled", created_at=100, started_at=90, ended_at=20)
    job(conn, "running", created_at=100, started_at=90)
    assert stage_metrics(conn).avg_duration_seconds == pytest.approx(2.25)


def test_average_queue_wait_covers_every_job_that_started_whatever_became_of_it(
    conn: Connection,
) -> None:
    job(conn, "succeeded", created_at=100, started_at=98, ended_at=90)
    job(conn, "failed", created_at=100, started_at=90, ended_at=80)
    job(conn, "running", created_at=100, started_at=70)
    job(conn, "pending", created_at=5_000)
    assert stage_metrics(conn).avg_queue_wait_seconds == pytest.approx((2 + 10 + 30) / 3)


def test_timings_are_absent_rather_than_zero_when_no_job_qualifies(conn: Connection) -> None:
    job(conn, "pending", created_at=10)
    job(conn, "cancelled", created_at=10, ended_at=5)
    stage = stage_metrics(conn)
    assert (stage.avg_duration_seconds, stage.avg_queue_wait_seconds) == (None, None)


def test_timings_of_one_stage_do_not_leak_into_the_other(conn: Connection) -> None:
    job(conn, "succeeded", "extraction", created_at=100, started_at=99, ended_at=98)
    job(conn, "succeeded", "classification", created_at=100, started_at=50, ended_at=10)
    metrics = read_metrics(conn, NOW)
    assert metrics.stages["extraction"].avg_duration_seconds == 1.0
    assert metrics.stages["classification"].avg_duration_seconds == 40.0
    assert metrics.stages["extraction"].avg_queue_wait_seconds == 1.0
    assert metrics.stages["classification"].avg_queue_wait_seconds == 50.0


def tokens_of(conn: Connection) -> OpsMetrics:
    first, second = current_run(conn), current_run(conn)
    add_token(conn, first, 0, 5, status="classified", tier=0, nlp_confidence="high")
    add_token(conn, first, 10, 15, status="classified", tier=1)
    add_token(conn, first, 20, 25, status="failed", tier=2, nlp_confidence="review")
    add_token(conn, second, 0, 5, status="classified", tier=1)
    add_token(conn, second, 10, 15, status="needs_review", tier=3, nlp_confidence="review")
    add_token(conn, second, 20, 25, tier=10)
    return read_metrics(conn, NOW)


def test_token_counts_add_up_across_all_documents_by_status_tier_and_band(
    conn: Connection,
) -> None:
    tokens = tokens_of(conn).tokens
    assert tokens.by_status == {"classified": 3, "failed": 1, "needs_review": 1, "pending": 1}
    assert tokens.by_tier == {"0": 1, "1": 2, "2": 1, "3": 1, "10": 1}
    assert tokens.by_band == {"high": 1, "low": 3, "review": 2}
    for breakdown in (tokens.by_status, tokens.by_tier, tokens.by_band):
        assert sum(breakdown.values()) == 6


def test_tiers_are_listed_in_numeric_order(conn: Connection) -> None:
    assert list(tokens_of(conn).tokens.by_tier) == ["0", "1", "2", "3", "10"]


def test_tokens_of_runs_no_document_points_at_are_left_out_of_every_breakdown(
    conn: Connection,
) -> None:
    current = current_run(conn)
    add_token(conn, current, 0, 5, status="classified")
    add_document(conn, "orphaned")
    stale = add_run(conn, "orphaned")
    add_token(conn, stale, 0, 5, tier=3, nlp_confidence="review")
    add_token(conn, stale, 10, 15, status="failed")
    tokens = read_metrics(conn, NOW).tokens
    assert tokens.by_status == {"classified": 1}
    assert tokens.by_tier == {"1": 1} and tokens.by_band == {"low": 1}


def test_llm_usage_is_reported_per_model_in_name_order(conn: Connection) -> None:
    calls(conn, "model-b", [50, 70], input_tokens=1_000, output_tokens=40)
    calls(conn, "model-a", [10], input_tokens=300, output_tokens=7)
    calls(conn, "model-b", [90], input_tokens=500, output_tokens=1)
    llm = read_metrics(conn, NOW).llm
    assert list(llm) == ["model-a", "model-b"]
    assert (llm["model-a"].calls, llm["model-a"].input_tokens, llm["model-a"].output_tokens) == (
        1, 300, 7,
    )  # fmt: skip
    assert (llm["model-b"].calls, llm["model-b"].input_tokens, llm["model-b"].output_tokens) == (
        3, 2_500, 81,
    )  # fmt: skip


def test_calls_are_broken_down_by_outcome_within_each_model(conn: Connection) -> None:
    calls(conn, "model-a", [10, 10, 10], outcome="ok")
    calls(conn, "model-a", [10, 10], outcome="rate_limited")
    calls(conn, "model-a", [10], outcome="invalid_output", error="not JSON")
    calls(conn, "model-b", [10], outcome="refused")
    llm = read_metrics(conn, NOW).llm
    assert llm["model-a"].by_outcome == {"invalid_output": 1, "ok": 3, "rate_limited": 2}
    assert llm["model-b"].by_outcome == {"refused": 1}
    assert sum(llm["model-a"].by_outcome.values()) == llm["model-a"].calls


@pytest.mark.parametrize(
    "latencies,p50,p95",
    [
        ([100], 100.0, 100.0),
        ([100, 200], 150.0, 195.0),
        ([30, 10, 20], 20.0, 29.0),
        ([10] * 19 + [1_000], 10.0, 59.5),
        (list(range(1, 101)), 50.5, 95.05),
    ],
)
def test_latency_percentiles_are_interpolated_over_all_calls_of_the_model(
    conn: Connection, latencies: list[int], p50: float, p95: float
) -> None:
    calls(conn, "model-a", latencies)
    calls(conn, "model-b", [9_999])
    model = read_metrics(conn, NOW).llm["model-a"]
    assert (model.p50_latency_ms, model.p95_latency_ms) == pytest.approx((p50, p95))


def test_failed_calls_count_towards_latency_and_token_totals(conn: Connection) -> None:
    calls(conn, "model-a", [100], input_tokens=10, output_tokens=5)
    calls(conn, "model-a", [300], outcome="timeout", input_tokens=10, output_tokens=0)
    model = read_metrics(conn, NOW).llm["model-a"]
    assert (model.p50_latency_ms, model.input_tokens, model.output_tokens) == (200.0, 20, 5)


def test_token_totals_beyond_two_billion_are_still_reported(conn: Connection) -> None:
    calls(conn, "model-a", [10, 10], input_tokens=1_500_000_000, output_tokens=5)
    assert read_metrics(conn, NOW).llm["model-a"].input_tokens == 3_000_000_000
